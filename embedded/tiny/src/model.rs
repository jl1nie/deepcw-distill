//! The streaming student, one chunk at a time: `deepcw_distill/streaming.py`'s
//! `StreamingStep`, operation for operation, on weights read in place from a [`Blob`].
//!
//! A step takes `2·chunk` spectrogram frames (15 ms each) and returns `chunk` output frames
//! (30 ms) of 42-class log-probs. With one chunk of look-ahead the output belongs to the
//! chunk fed one step earlier, and the first step's output is to be dropped.

use alloc::vec;
use alloc::vec::Vec;
use libm::{cosf, expf, logf, sinf, sqrtf};

use crate::blob::{Blob, Config, Error};
use crate::ops::{dot, layer_norm, layer_norm_to, linear, log_softmax, sigmoid, silu};
use crate::{BLANK, N42};

struct Norm<'a> {
    g: &'a [f32],
    b: &'a [f32],
}

struct Lin<'a> {
    w: &'a [f32],
    b: &'a [f32],
    din: usize,
    dout: usize,
}

impl Lin<'_> {
    fn run(&self, x: &[f32], rows: usize, y: &mut [f32]) {
        linear(self.w, self.b, x, rows, self.din, self.dout, y);
    }
}

struct Ffn<'a> {
    norm: Norm<'a>,
    l1: Lin<'a>,
    l2: Lin<'a>,
}

struct Layer<'a> {
    ffn1: Ffn<'a>,
    ffn2: Ffn<'a>,
    attn_norm: Norm<'a>,
    qkv: Lin<'a>,
    attn_out: Lin<'a>,
    conv_norm: Norm<'a>,
    pw_in: Lin<'a>,
    dw_w: &'a [f32],
    dw_b: &'a [f32],
    pw_out: Lin<'a>,
    final_norm: Norm<'a>,
}

pub struct Model<'a> {
    pub cfg: Config,
    /// front-end channels, input first: [1, c0, c1, c2]
    chans: [usize; 4],
    /// frequency bins at each front-end input, and after the last: [65, 33, 17, 9]
    freqs: [usize; 4],
    fe: [(&'a [f32], &'a [f32]); 3],
    in_proj: Lin<'a>,
    in_norm: Norm<'a>,
    layers: Vec<Layer<'a>>,
    out_norm: Norm<'a>,
    cls: Lin<'a>,
    fold: Option<([usize; 4], [usize; 4])>,
    /// RoPE angles for positions -L .. 2C-1: cos and sin, `half` each
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

/// Everything the model carries from one chunk to the next (see `state_shapes` in
/// streaming.py), plus scratch.
pub struct State {
    fe: [Vec<f32>; 3],
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    cv: Vec<Vec<f32>>,
    valid: Vec<f32>,
    pend: Vec<f32>,
    pvalid: f32,
    valid_top: Vec<f32>,
    ps: [f32; 4],
}

impl State {
    /// Number of `f32` values held (the memory budget of one decoder).
    pub fn floats(&self) -> usize {
        self.fe.iter().map(Vec::len).sum::<usize>()
            + self.k.iter().chain(&self.v).chain(&self.cv).map(Vec::len).sum::<usize>()
            + self.valid.len()
            + self.pend.len()
            + 1
            + self.valid_top.len()
            + 4
    }

    pub fn clear(&mut self) {
        for b in self.fe.iter_mut().chain(&mut self.k).chain(&mut self.v).chain(&mut self.cv) {
            b.fill(0.0);
        }
        self.valid.fill(0.0);
        self.pend.fill(0.0);
        self.pvalid = 0.0;
        self.valid_top.fill(0.0);
        self.ps = [0.0; 4];
    }
}

fn norm<'a>(b: &Blob<'a>, name: &str, d: usize) -> Result<Norm<'a>, Error> {
    Ok(Norm { g: b.get(&alloc::format!("{name}.g"), d)?, b: b.get(&alloc::format!("{name}.b"), d)? })
}

fn lin<'a>(b: &Blob<'a>, name: &str, din: usize, dout: usize) -> Result<Lin<'a>, Error> {
    Ok(Lin { w: b.get(&alloc::format!("{name}.w"), din * dout)?, b: b.get(&alloc::format!("{name}.b"), dout)?, din, dout })
}

impl<'a> Model<'a> {
    pub fn new(b: &Blob<'a>) -> Result<Self, Error> {
        let c = b.config;
        let d = c.d_model;
        if c.lookahead_chunks > 1 || !d.is_multiple_of(c.num_heads) || (c.num_classes != N42 && c.num_classes != N42 + 4) {
            return Err(Error::Shape);
        }
        let chans = [1, c.frontend[0], c.frontend[1], c.frontend[2]];
        let mut freqs = [c.freq_bins, 0, 0, 0];
        for i in 0..3 {
            freqs[i + 1] = (freqs[i] - 1) / 2 + 1;
        }
        let mut fe = [(&[][..], &[][..]); 3];
        for (i, f) in fe.iter_mut().enumerate() {
            *f = (
                b.get(&alloc::format!("fe{i}.w"), chans[i + 1] * chans[i] * 9)?,
                b.get(&alloc::format!("fe{i}.b"), chans[i + 1])?,
            );
        }
        let h = d * c.ffn_mult;
        let mut layers = Vec::with_capacity(c.num_layers);
        for j in 0..c.num_layers {
            let p = alloc::format!("L{j}");
            let ffn = |f: &str| -> Result<Ffn<'a>, Error> {
                Ok(Ffn {
                    norm: norm(b, &alloc::format!("{p}.{f}.norm"), d)?,
                    l1: lin(b, &alloc::format!("{p}.{f}.l1"), d, h)?,
                    l2: lin(b, &alloc::format!("{p}.{f}.l2"), h, d)?,
                })
            };
            layers.push(Layer {
                ffn1: ffn("ffn1")?,
                ffn2: ffn("ffn2")?,
                attn_norm: norm(b, &alloc::format!("{p}.attn_norm"), d)?,
                qkv: lin(b, &alloc::format!("{p}.qkv"), d, 3 * d)?,
                attn_out: lin(b, &alloc::format!("{p}.attn_out"), d, d)?,
                conv_norm: norm(b, &alloc::format!("{p}.conv_norm"), d)?,
                pw_in: lin(b, &alloc::format!("{p}.pw_in"), d, 2 * d)?,
                dw_w: b.get(&alloc::format!("{p}.dw.w"), d * c.conv_kernel)?,
                dw_b: b.get(&alloc::format!("{p}.dw.b"), d)?,
                pw_out: lin(b, &alloc::format!("{p}.pw_out"), d, d)?,
                final_norm: norm(b, &alloc::format!("{p}.final_norm"), d)?,
            });
        }
        let fold = if c.num_classes > N42 {
            let f = b.get("fold.first", 4)?;
            let s = b.get("fold.second", 4)?;
            Some((core::array::from_fn(|j| f[j] as usize), core::array::from_fn(|j| s[j] as usize)))
        } else {
            None
        };
        // rope(): freq_i = exp(i * -ln(10000) / half), angle = pos * freq_i (float32)
        let dh = d / c.num_heads;
        let half = dh / 2;
        let l = c.left_chunks * c.chunk;
        let npos = l + 2 * c.chunk;
        let mut rope_cos = vec![0.0; npos * half];
        let mut rope_sin = vec![0.0; npos * half];
        for p in 0..npos {
            let pos = p as f32 - l as f32;
            for i in 0..half {
                let freq = expf(i as f32 * (-logf(10000.0) / half as f32));
                let a = pos * freq;
                rope_cos[p * half + i] = cosf(a);
                rope_sin[p * half + i] = sinf(a);
            }
        }
        Ok(Self {
            cfg: c,
            chans,
            freqs,
            fe,
            in_proj: lin(b, "in_proj", chans[3] * freqs[3], d)?,
            in_norm: norm(b, "in_norm", d)?,
            layers,
            out_norm: norm(b, "out_norm", d)?,
            cls: lin(b, "cls", d, c.num_classes)?,
            fold,
            rope_cos,
            rope_sin,
        })
    }

    /// Spectrogram frames per step.
    pub fn input_frames(&self) -> usize {
        2 * self.cfg.chunk
    }

    fn left(&self) -> usize {
        self.cfg.left_chunks * self.cfg.chunk
    }

    pub fn new_state(&self) -> State {
        let c = self.cfg;
        let (d, l, hd) = (c.d_model, self.left(), c.d_model);
        let n = c.num_layers;
        State {
            fe: core::array::from_fn(|i| vec![0.0; self.chans[i] * 2 * self.freqs[i]]),
            k: (0..n).map(|_| vec![0.0; l * hd]).collect(),
            v: (0..n).map(|_| vec![0.0; l * hd]).collect(),
            cv: (0..n).map(|_| vec![0.0; d * (c.conv_kernel - 1)]).collect(),
            valid: vec![0.0; l],
            pend: vec![0.0; c.chunk * d],
            pvalid: 0.0,
            valid_top: vec![0.0; l],
            ps: [0.0; 4],
        }
    }

    /// One step: `spec` holds `2·chunk` frames of `freq_bins` (normalised), `out` receives
    /// `chunk` rows of 42 log-probs.
    pub fn step(&self, spec: &[f32], st: &mut State, out: &mut [f32]) {
        let c = self.cfg;
        let (d, cn) = (c.d_model, c.chunk);
        assert_eq!(spec.len(), 2 * cn * c.freq_bins);
        assert_eq!(out.len(), cn * N42);

        // --- front end: causal 3x3 convs, each fed the last 2 input frames of the last step
        let mut x: Vec<f32> = spec.to_vec(); // [cin][t][f]
        let mut tin = 2 * cn;
        for i in 0..3 {
            let (cin, cout, f, fo) = (self.chans[i], self.chans[i + 1], self.freqs[i], self.freqs[i + 1]);
            let rows = tin + 2;
            let mut xin = vec![0.0f32; cin * rows * f];
            for ch in 0..cin {
                xin[ch * rows * f..ch * rows * f + 2 * f].copy_from_slice(&st.fe[i][ch * 2 * f..(ch + 1) * 2 * f]);
                xin[ch * rows * f + 2 * f..(ch + 1) * rows * f].copy_from_slice(&x[ch * tin * f..(ch + 1) * tin * f]);
                st.fe[i][ch * 2 * f..(ch + 1) * 2 * f].copy_from_slice(&xin[ch * rows * f + tin * f..(ch + 1) * rows * f]);
            }
            let stride = if i == 0 { 2 } else { 1 };
            let tout = (rows - 3) / stride + 1;
            let (w, b) = self.fe[i];
            let mut y = vec![0.0f32; cout * tout * fo];
            for o in 0..cout {
                for t in 0..tout {
                    for q in 0..fo {
                        let mut s = b[o];
                        for ch in 0..cin {
                            let wk = &w[(o * cin + ch) * 9..(o * cin + ch) * 9 + 9];
                            for dt in 0..3 {
                                let r = &xin[(ch * rows + t * stride + dt) * f..(ch * rows + t * stride + dt + 1) * f];
                                for df in 0..3 {
                                    let fi = 2 * q + df;
                                    if fi >= 1 && fi - 1 < f {
                                        s += wk[dt * 3 + df] * r[fi - 1];
                                    }
                                }
                            }
                        }
                        y[(o * tout + t) * fo + q] = s.max(0.0);
                    }
                }
            }
            x = y;
            tin = tout;
        }
        debug_assert_eq!(tin, cn);
        let (c3, f3) = (self.chans[3], self.freqs[3]);
        let mut flat = vec![0.0f32; cn * c3 * f3]; // [t][c*F + f]
        for ch in 0..c3 {
            for t in 0..cn {
                for q in 0..f3 {
                    flat[t * c3 * f3 + ch * f3 + q] = x[(ch * cn + t) * f3 + q];
                }
            }
        }
        let mut h = vec![0.0f32; cn * d];
        self.in_proj.run(&flat, cn, &mut h);
        layer_norm(&mut h, cn, d, self.in_norm.g, self.in_norm.b);

        // --- encoder
        let top = c.num_layers - 1;
        let l = self.left();
        let mut kv_valid = st.valid.clone();
        kv_valid.extend(core::iter::repeat_n(1.0, cn));
        for (j, layer) in self.layers.iter().enumerate() {
            if c.lookahead_chunks == 1 && j == top {
                h = self.top_lookahead(layer, j, &h, st);
                break;
            }
            self.ffn_half(&layer.ffn1, &mut h, cn);
            let mut y = vec![0.0f32; cn * d];
            layer_norm_to(&h, &mut y, cn, d, layer.attn_norm.g, layer.attn_norm.b);
            let mut qkv = vec![0.0f32; cn * 3 * d];
            layer.qkv.run(&y, cn, &mut qkv);
            let a = self.attend(&qkv, cn, &[&qkv], &mut st.k[j], &mut st.v[j], &kv_valid, true);
            let mut o = vec![0.0f32; cn * d];
            layer.attn_out.run(&a, cn, &mut o);
            for (hv, ov) in h.iter_mut().zip(&o) {
                *hv += ov;
            }
            self.conv_module(layer, &mut h, &mut st.cv[j], true);
            self.ffn_half(&layer.ffn2, &mut h, cn);
            layer_norm(&mut h, cn, d, layer.final_norm.g, layer.final_norm.b);
        }
        st.valid.copy_from_slice(&kv_valid[kv_valid.len() - l..]);

        // --- output
        let nc = c.num_classes;
        layer_norm(&mut h, cn, d, self.out_norm.g, self.out_norm.b);
        let mut lp = vec![0.0f32; cn * nc];
        self.cls.run(&h, cn, &mut lp);
        for r in lp.chunks_mut(nc) {
            log_softmax(r);
        }
        match self.fold {
            None => out.copy_from_slice(&lp),
            Some((first, second)) => {
                let mut prev = st.ps;
                for t in 0..cn {
                    let r = &lp[t * nc..(t + 1) * nc];
                    let mut cur = [0.0f32; N42];
                    for (k, v) in cur.iter_mut().enumerate() {
                        *v = expf(r[k]);
                    }
                    let pp: [f32; 4] = core::array::from_fn(|k| expf(r[N42 + k]));
                    for k in 0..4 {
                        cur[first[k]] += pp[k];
                    }
                    // a share q of this frame's blank mass becomes the last prosign's letter 2
                    let q: f32 = prev.iter().sum();
                    let moved = q * cur[BLANK];
                    let mut res = cur;
                    for k in 0..4 {
                        res[second[k]] += moved * prev[k] / q.max(1e-12);
                    }
                    res[BLANK] -= moved;
                    for (k, v) in res.iter().enumerate() {
                        out[t * N42 + k] = logf(v.max(1e-30));
                    }
                    prev = pp;
                }
                let keep = if c.lookahead_chunks == 1 { st.pvalid_before_step() } else { 1.0 };
                st.ps = prev.map(|v| v * keep);
            }
        }
        if c.lookahead_chunks == 1 {
            st.pvalid = 1.0;
        }
    }

    /// x += 0.5 · FFN(x)
    fn ffn_half(&self, f: &Ffn, x: &mut [f32], rows: usize) {
        let d = self.cfg.d_model;
        let mut y = vec![0.0f32; rows * d];
        layer_norm_to(x, &mut y, rows, d, f.norm.g, f.norm.b);
        let mut m = vec![0.0f32; rows * f.l1.dout];
        f.l1.run(&y, rows, &mut m);
        for v in m.iter_mut() {
            *v = silu(*v);
        }
        f.l2.run(&m, rows, &mut y);
        for (xv, yv) in x.iter_mut().zip(&y) {
            *xv += 0.5 * yv;
        }
    }

    /// Multi-head attention of the `rows` queries in `q_src` (a [rows, 3d] qkv block) over the
    /// cached keys followed by the keys of every block in `kv_new`. With `update`, the cache
    /// keeps the last L keys of (cache, first block of kv_new).
    #[allow(clippy::too_many_arguments)]
    fn attend(&self, q_src: &[f32], rows: usize, kv_new: &[&[f32]], kc: &mut [f32], vc: &mut [f32], kv_valid: &[f32], update: bool) -> Vec<f32> {
        let c = self.cfg;
        let (d, nh) = (c.d_model, c.num_heads);
        let dh = d / nh;
        let half = dh / 2;
        let l = self.left();
        let nk = l + kv_new.len() * rows;
        debug_assert_eq!(kv_valid.len(), nk);
        let scale = 1.0 / sqrtf(dh as f32);
        let mut out = vec![0.0f32; rows * d];
        let mut keys = vec![0.0f32; nk * dh];
        let mut vals = vec![0.0f32; nk * dh];
        let mut qr = vec![0.0f32; dh];
        let mut sc = vec![0.0f32; nk];
        let rope = |src: &[f32], pos_idx: usize, dst: &mut [f32]| {
            let cs = &self.rope_cos[pos_idx * half..(pos_idx + 1) * half];
            let sn = &self.rope_sin[pos_idx * half..(pos_idx + 1) * half];
            for i in 0..half {
                let (x1, x2) = (src[i], src[half + i]);
                dst[i] = x1 * cs[i] - x2 * sn[i];
                dst[half + i] = x1 * sn[i] + x2 * cs[i];
            }
            if dh % 2 == 1 {
                dst[dh - 1] = src[dh - 1];
            }
        };
        for hh in 0..nh {
            // keys: the cache (positions -L..-1), then each new block (0.., C..)
            for s in 0..l {
                rope(&kc[(hh * l + s) * dh..(hh * l + s + 1) * dh], s, &mut keys[s * dh..(s + 1) * dh]);
                vals[s * dh..(s + 1) * dh].copy_from_slice(&vc[(hh * l + s) * dh..(hh * l + s + 1) * dh]);
            }
            for (bi, blk) in kv_new.iter().enumerate() {
                for t in 0..rows {
                    let s = l + bi * rows + t;
                    let kof = t * 3 * d + d + hh * dh;
                    let vof = t * 3 * d + 2 * d + hh * dh;
                    rope(&blk[kof..kof + dh], s, &mut keys[s * dh..(s + 1) * dh]);
                    vals[s * dh..(s + 1) * dh].copy_from_slice(&blk[vof..vof + dh]);
                }
            }
            for t in 0..rows {
                let qof = t * 3 * d + hh * dh;
                rope(&q_src[qof..qof + dh], l + t, &mut qr);
                let mut m = f32::NEG_INFINITY;
                for s in 0..nk {
                    if kv_valid[s] > 0.5 {
                        sc[s] = dot(&qr, &keys[s * dh..(s + 1) * dh]) * scale;
                        m = m.max(sc[s]);
                    }
                }
                let mut z = 0.0f32;
                for s in 0..nk {
                    sc[s] = if kv_valid[s] > 0.5 { expf(sc[s] - m) } else { 0.0 };
                    z += sc[s];
                }
                let o = &mut out[t * d + hh * dh..t * d + (hh + 1) * dh];
                for s in 0..nk {
                    if sc[s] != 0.0 {
                        let p = sc[s] / z;
                        for (e, ov) in o.iter_mut().enumerate() {
                            *ov += p * vals[s * dh + e];
                        }
                    }
                }
            }
            if update {
                // cache <- last L of (cache, first new block), unrotated
                let kh = &mut kc[hh * l * dh..(hh + 1) * l * dh];
                let vh = &mut vc[hh * l * dh..(hh + 1) * l * dh];
                kh.copy_within(rows * dh.., 0);
                vh.copy_within(rows * dh.., 0);
                let blk = kv_new[0];
                for t in 0..rows {
                    let s = l - rows + t;
                    let kof = t * 3 * d + d + hh * dh;
                    let vof = t * 3 * d + 2 * d + hh * dh;
                    kh[s * dh..(s + 1) * dh].copy_from_slice(&blk[kof..kof + dh]);
                    vh[s * dh..(s + 1) * dh].copy_from_slice(&blk[vof..vof + dh]);
                }
            }
        }
        out
    }

    /// x += ConvModule(x) with the causal depthwise history `cv` [d, K-1]; the history is
    /// advanced only with `advance`.
    fn conv_module(&self, layer: &Layer, x: &mut [f32], cv: &mut [f32], advance: bool) {
        let c = self.cfg;
        let (d, cn, k) = (c.d_model, c.chunk, c.conv_kernel);
        let mut y = vec![0.0f32; cn * d];
        layer_norm_to(x, &mut y, cn, d, layer.conv_norm.g, layer.conv_norm.b);
        let mut p = vec![0.0f32; cn * 2 * d];
        layer.pw_in.run(&y, cn, &mut p);
        // GLU: first half * sigmoid(second half); into gin [d][K-1+C] after the history
        let w = k - 1 + cn;
        let mut gin = vec![0.0f32; d * w];
        for ch in 0..d {
            gin[ch * w..ch * w + k - 1].copy_from_slice(&cv[ch * (k - 1)..(ch + 1) * (k - 1)]);
            for t in 0..cn {
                gin[ch * w + k - 1 + t] = p[t * 2 * d + ch] * sigmoid(p[t * 2 * d + d + ch]);
            }
        }
        if advance {
            for ch in 0..d {
                cv[ch * (k - 1)..(ch + 1) * (k - 1)].copy_from_slice(&gin[ch * w + cn..(ch + 1) * w]);
            }
        }
        for ch in 0..d {
            let wk = &layer.dw_w[ch * k..(ch + 1) * k];
            for t in 0..cn {
                let s = layer.dw_b[ch] + dot(wk, &gin[ch * w + t..ch * w + t + k]);
                y[t * d + ch] = silu(s);
            }
        }
        layer.pw_out.run(&y, cn, &mut p[..cn * d]);
        for (xv, pv) in x.iter_mut().zip(&p[..cn * d]) {
            *xv += pv;
        }
    }

    /// The top layer with one chunk of look-ahead: finishes the pending chunk (its input kept
    /// in `pend`), which attends to the cache, itself and the new chunk. Returns its output.
    fn top_lookahead(&self, layer: &Layer, j: usize, x_new: &[f32], st: &mut State) -> Vec<f32> {
        let c = self.cfg;
        let (d, cn) = (c.d_model, c.chunk);
        let l = self.left();
        let pv = st.pvalid;
        let mut xp = st.pend.clone();
        st.pend.copy_from_slice(x_new);
        let mut xc = x_new.to_vec();
        self.ffn_half(&layer.ffn1, &mut xp, cn);
        self.ffn_half(&layer.ffn1, &mut xc, cn);
        let mut y = vec![0.0f32; cn * d];
        let mut qkv_p = vec![0.0f32; cn * 3 * d];
        let mut qkv_c = vec![0.0f32; cn * 3 * d];
        layer_norm_to(&xp, &mut y, cn, d, layer.attn_norm.g, layer.attn_norm.b);
        layer.qkv.run(&y, cn, &mut qkv_p);
        layer_norm_to(&xc, &mut y, cn, d, layer.attn_norm.g, layer.attn_norm.b);
        layer.qkv.run(&y, cn, &mut qkv_c);
        let mut kv_valid = st.valid_top.clone();
        kv_valid.extend(core::iter::repeat_n(pv, cn));
        kv_valid.extend(core::iter::repeat_n(1.0, cn));
        let a = self.attend(&qkv_p, cn, &[&qkv_p, &qkv_c], &mut st.k[j], &mut st.v[j], &kv_valid, true);
        st.valid_top.copy_within(cn.., 0);
        st.valid_top[l - cn..].fill(pv);
        let mut o = vec![0.0f32; cn * d];
        layer.attn_out.run(&a, cn, &mut o);
        for (xv, ov) in xp.iter_mut().zip(&o) {
            *xv += ov;
        }
        // the very first step has no real pending chunk: its conv history stays as is
        self.conv_module(layer, &mut xp, &mut st.cv[j], pv > 0.5);
        self.ffn_half(&layer.ffn2, &mut xp, cn);
        layer_norm(&mut xp, cn, d, layer.final_norm.g, layer.final_norm.b);
        xp
    }
}

impl State {
    /// `pvalid` as it was when the step began (the step sets it to 1 at its very end).
    fn pvalid_before_step(&self) -> f32 {
        self.pvalid
    }
}
