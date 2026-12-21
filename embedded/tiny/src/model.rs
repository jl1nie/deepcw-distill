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
use crate::ops::{as_f32, as_i8, as_i8_mut, dot, dot_i8_rows, exp, exp_fn, sigmoid_fn, silu_fn, layer_norm, layer_norm_to, linear, log_softmax, par2, quantize_row, round_i8, absmax, sigmoid, silu, QLin, Shared, A16, A16q};
use crate::prof::{self, Part};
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
    /// int8 copy of `w`, once [`Model::quantize`] has run
    q: Option<QLin>,
}

impl Lin<'_> {
    fn run(&self, x: &[f32], rows: usize, y: &mut [f32]) {
        self.run_act(x, rows, y, false);
    }

    /// With `act_silu`, the outputs go through SiLU.
    fn run_act(&self, x: &[f32], rows: usize, y: &mut [f32], act_silu: bool) {
        let t0 = prof::now();
        match &self.q {
            Some(q) => q.run(self.b, x, rows, self.din, self.dout, y, act_silu),
            None => {
                linear(self.w, self.b, x, rows, self.din, self.dout, y);
                if act_silu {
                    for v in y[..rows * self.dout].iter_mut() {
                        *v = silu(*v);
                    }
                }
            }
        }
        prof::add(Part::Linear, t0);
    }

    fn quantize(&mut self) -> usize {
        let q = QLin::new(self.w, self.din, self.dout);
        let n = q.bytes();
        self.q = Some(q);
        n
    }
}

/// Which layers [`Model::quantize`] turns to int8.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quant {
    /// the encoder's linear layers (feed-forward, attention projections, pointwise convs)
    Encoder,
    /// those, the input projection and the front-end convs
    AllButClassifier,
    /// every linear layer and conv except the depthwise convs
    All,
}

struct Ffn<'a> {
    norm: Norm<'a>,
    l1: Lin<'a>,
    l2: Lin<'a>,
}

/// A conformer conv module: LayerNorm, pointwise to 2d, GLU, causal depthwise (BN folded),
/// SiLU, pointwise. With look-ahead (the top layer's mixer) the caller passes the next chunk too.
struct ConvMod<'a> {
    norm: Norm<'a>,
    pw_in: Lin<'a>,
    dw_w: &'a [f32],
    dw_b: &'a [f32],
    k: usize,
    pw_out: Lin<'a>,
}

struct Attn<'a> {
    norm: Norm<'a>,
    qkv: Lin<'a>,
    out: Lin<'a>,
}

struct Layer<'a> {
    ffn1: Ffn<'a>,
    ffn2: Ffn<'a>,
    /// the token mixer: self-attention, or (cfg.mixer_kernel > 0) a second conv module
    attn: Option<Attn<'a>>,
    mix: Option<ConvMod<'a>>,
    conv: ConvMod<'a>,
    final_norm: Norm<'a>,
}

pub struct Model<'a> {
    pub cfg: Config,
    /// front-end channels, input first: [1, c0, c1, c2]
    chans: [usize; 4],
    /// frequency bins at each front-end input, and after the last: [65, 33, 17, 9]
    freqs: [usize; 4],
    /// front-end convs as linear layers over 3x3 patches: din = cin·9 (ch, dt, df)
    fe: [Lin<'a>; 3],
    in_proj: Lin<'a>,
    in_norm: Norm<'a>,
    layers: Vec<Layer<'a>>,
    out_norm: Norm<'a>,
    cls: Lin<'a>,
    fold: Option<([usize; 4], [usize; 4])>,
    /// RoPE angles for positions -L .. 2C-1: cos and sin, `half` each
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    /// the RoPE frequencies, `half` of them
    rope_freq: Vec<f32>,
    /// int8 attention with int8 caches ([`Model::quantize_attention`])
    qattn: bool,
}

/// The int8 key/value caches of one layer (int8 attention): per head, keys [L][dk] rotated by
/// their absolute position (dk = dh rounded up to 16), values transposed [dh][L]; one scale
/// per cached row. Slots form the same ring as the float caches.
#[derive(Clone)]
pub struct QCache {
    k: Vec<A16q>,
    ks: Vec<f32>,
    v: Vec<A16q>,
    vs: Vec<f32>,
}

impl QCache {
    fn bytes(&self) -> usize {
        (self.k.len() + self.v.len()) * 16 + (self.ks.len() + self.vs.len()) * 4
    }
}

/// Everything the model carries from one chunk to the next (see `state_shapes` in
/// streaming.py), plus scratch. Cloned to look ahead without changing it (`peek` in the app).
#[derive(Clone)]
pub struct State {
    fe: [Vec<f32>; 3],
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    cv: Vec<Vec<f32>>,
    /// conv mixer histories [d, mixer_kernel-1] (empty with attention)
    mx: Vec<Vec<f32>>,
    /// per layer: the ring slot of the oldest cached key (the caches are rings of L rows)
    kpos: Vec<usize>,
    valid: Vec<f32>,
    pend: Vec<f32>,
    pvalid: f32,
    valid_top: Vec<f32>,
    ps: [f32; 4],
    /// int8 caches, per layer (int8 attention only)
    qc: Vec<QCache>,
    /// steps since the state was cleared (absolute positions for the int8 caches' RoPE)
    steps: i64,
}

impl State {
    /// Memory held, in `f32` units (the memory budget of one decoder; int8 caches count a
    /// quarter each).
    pub fn floats(&self) -> usize {
        self.qc.iter().map(QCache::bytes).sum::<usize>().div_ceil(4)
            + self.fe.iter().map(Vec::len).sum::<usize>()
            + self.k.iter().chain(&self.v).chain(&self.cv).chain(&self.mx).map(Vec::len).sum::<usize>()
            + self.valid.len()
            + self.pend.len()
            + 1
            + self.valid_top.len()
            + 4
    }

    pub fn clear(&mut self) {
        for b in self.fe.iter_mut().chain(&mut self.k).chain(&mut self.v).chain(&mut self.cv).chain(&mut self.mx) {
            b.fill(0.0);
        }
        self.kpos.fill(0);
        self.valid.fill(0.0);
        self.pend.fill(0.0);
        self.pvalid = 0.0;
        self.valid_top.fill(0.0);
        self.ps = [0.0; 4];
        for q in self.qc.iter_mut() {
            q.k.fill(A16q([0; 16]));
            q.v.fill(A16q([0; 16]));
            q.ks.fill(0.0);
            q.vs.fill(0.0);
        }
        self.steps = 0;
    }
}

fn norm<'a>(b: &Blob<'a>, name: &str, d: usize) -> Result<Norm<'a>, Error> {
    Ok(Norm { g: b.get(&alloc::format!("{name}.g"), d)?, b: b.get(&alloc::format!("{name}.b"), d)? })
}

fn lin<'a>(b: &Blob<'a>, name: &str, din: usize, dout: usize) -> Result<Lin<'a>, Error> {
    Ok(Lin { w: b.get(&alloc::format!("{name}.w"), din * dout)?, b: b.get(&alloc::format!("{name}.b"), dout)?, din, dout, q: None })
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
        let fe = [
            lin(b, "fe0", chans[0] * 9, chans[1])?,
            lin(b, "fe1", chans[1] * 9, chans[2])?,
            lin(b, "fe2", chans[2] * 9, chans[3])?,
        ];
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
            // the conv module's tensors are L{j}.conv_norm, .pw_in, .dw.w/b, .pw_out; the
            // mixer's L{j}.mix.norm, .mix.pw_in, .mix.dw.w/b, .mix.pw_out
            let conv = |mixer: bool, k: usize| -> Result<ConvMod<'a>, Error> {
                let q = if mixer { "mix." } else { "" };
                let n = if mixer { "mix.norm" } else { "conv_norm" };
                Ok(ConvMod {
                    norm: norm(b, &alloc::format!("{p}.{n}"), d)?,
                    pw_in: lin(b, &alloc::format!("{p}.{q}pw_in"), d, 2 * d)?,
                    dw_w: b.get(&alloc::format!("{p}.{q}dw.w"), d * k)?,
                    dw_b: b.get(&alloc::format!("{p}.{q}dw.b"), d)?,
                    k,
                    pw_out: lin(b, &alloc::format!("{p}.{q}pw_out"), d, d)?,
                })
            };
            let (attn, mix) = if c.mixer_kernel > 0 {
                let right = if j + 1 == c.num_layers { c.lookahead_chunks * c.chunk } else { 0 };
                (None, Some(conv(true, c.mixer_kernel + right)?))
            } else {
                let attn = Attn {
                    norm: norm(b, &alloc::format!("{p}.attn_norm"), d)?,
                    qkv: lin(b, &alloc::format!("{p}.qkv"), d, 3 * d)?,
                    out: lin(b, &alloc::format!("{p}.attn_out"), d, d)?,
                };
                (Some(attn), None)
            };
            layers.push(Layer {
                ffn1: ffn("ffn1")?,
                ffn2: ffn("ffn2")?,
                attn,
                mix,
                conv: conv(false, c.conv_kernel)?,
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
        let rope_freq: Vec<f32> = (0..half).map(|i| expf(i as f32 * (-logf(10000.0) / half as f32))).collect();
        for p in 0..npos {
            let pos = p as f32 - l as f32;
            for (i, &freq) in rope_freq.iter().enumerate() {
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
            rope_freq,
            qattn: false,
        })
    }

    /// Attention in int8, with int8 key/value caches (a quarter of the memory; keys are cached
    /// rotated by absolute position, which leaves every score as it was). Needs L and the
    /// chunk to be multiples of 16; returns whether it is on. Make states after this.
    pub fn quantize_attention(&mut self) -> bool {
        let c = self.cfg;
        self.qattn = c.mixer_kernel == 0 && self.left().is_multiple_of(16) && c.chunk.is_multiple_of(16);
        self.qattn
    }

    /// Turn the chosen layers to int8 (weights copied to the heap); returns the bytes held.
    pub fn quantize(&mut self, which: Quant) -> usize {
        let mut n = 0;
        for l in self.layers.iter_mut() {
            for lin in [&mut l.ffn1.l1, &mut l.ffn1.l2, &mut l.ffn2.l1, &mut l.ffn2.l2, &mut l.conv.pw_in, &mut l.conv.pw_out] {
                n += lin.quantize();
            }
            if let Some(a) = l.attn.as_mut() {
                n += a.qkv.quantize() + a.out.quantize();
            }
            if let Some(m) = l.mix.as_mut() {
                n += m.pw_in.quantize() + m.pw_out.quantize();
            }
        }
        if which != Quant::Encoder {
            n += self.in_proj.quantize();
            for f in self.fe.iter_mut() {
                n += f.quantize();
            }
        }
        if which == Quant::All {
            n += self.cls.quantize();
        }
        n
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
        let kv = if self.qattn || c.mixer_kernel > 0 { 0 } else { l * hd };
        State {
            fe: core::array::from_fn(|i| vec![0.0; self.chans[i] * 2 * self.freqs[i]]),
            k: (0..n).map(|_| vec![0.0; kv]).collect(),
            v: (0..n).map(|_| vec![0.0; kv]).collect(),
            cv: (0..n).map(|_| vec![0.0; d * (c.conv_kernel - 1)]).collect(),
            mx: (0..n).map(|_| vec![0.0; if c.mixer_kernel > 0 { d * (c.mixer_kernel - 1) } else { 0 }]).collect(),
            kpos: vec![0; n],
            valid: vec![0.0; l],
            pend: vec![0.0; c.chunk * d],
            pvalid: 0.0,
            valid_top: vec![0.0; l],
            ps: [0.0; 4],
            qc: if self.qattn {
                let (nh, dh) = (c.num_heads, d / c.num_heads);
                let dk = dh.next_multiple_of(16);
                (0..n)
                    .map(|_| QCache {
                        k: vec![A16q([0; 16]); nh * l * dk / 16 + 1],
                        ks: vec![0.0; nh * l],
                        v: vec![A16q([0; 16]); nh * dh * l / 16 + 1],
                        vs: vec![0.0; nh * l],
                    })
                    .collect()
            } else {
                Vec::new()
            },
            steps: 0,
        }
    }

    /// One step: `spec` holds `2·chunk` frames of `freq_bins` (normalised), `out` receives
    /// `chunk` rows of 42 log-probs.
    pub fn step(&self, spec: &[f32], st: &mut State, out: &mut [f32]) {
        let c = self.cfg;
        let (d, cn) = (c.d_model, c.chunk);
        assert_eq!(spec.len(), 2 * cn * c.freq_bins);
        assert_eq!(out.len(), cn * N42);
        let t_step = prof::now();

        // --- front end: causal 3x3 convs, each fed the last 2 input frames of the last step
        let t_front = prof::now();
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
            // 3x3 patches [q][ch·9 + dt·3 + df] of one output frame at a time, frequency padded
            // by 1 with zeros, through the conv as a linear layer
            let din = cin * 9;
            let mut pat = vec![0.0f32; fo * din];
            let mut z = vec![0.0f32; tout * fo * cout];
            let fp = 2 * fo + 1;
            let mut rp = vec![0.0f32; fp];
            for t in 0..tout {
                let tp = prof::now();
                for ch in 0..cin {
                    for dt in 0..3 {
                        let tr = t * stride + dt;
                        rp[1..1 + f].copy_from_slice(&xin[(ch * rows + tr) * f..(ch * rows + tr + 1) * f]);
                        for q in 0..fo {
                            let o = q * din + ch * 9 + dt * 3;
                            pat[o..o + 3].copy_from_slice(&rp[2 * q..2 * q + 3]);
                        }
                    }
                }
                prof::add(Part::Patches, tp);
                self.fe[i].run(&pat, fo, &mut z[t * fo * cout..(t + 1) * fo * cout]);
            }
            let tr = prof::now();
            let mut y = vec![0.0f32; cout * tout * fo];
            for o in 0..cout {
                for tq in 0..tout * fo {
                    y[o * tout * fo + tq] = z[tq * cout + o].max(0.0);
                }
            }
            x = y;
            tin = tout;
            prof::add(Part::FrontReshape, tr);
        }
        debug_assert_eq!(tin, cn);
        let (c3, f3) = (self.chans[3], self.freqs[3]);
        let tr = prof::now();
        let mut flat = vec![0.0f32; cn * c3 * f3]; // [t][c*F + f]
        for ch in 0..c3 {
            for t in 0..cn {
                for q in 0..f3 {
                    flat[t * c3 * f3 + ch * f3 + q] = x[(ch * cn + t) * f3 + q];
                }
            }
        }
        prof::add(Part::FrontReshape, tr);
        let mut h = vec![0.0f32; cn * d];
        self.in_proj.run(&flat, cn, &mut h);
        layer_norm(&mut h, cn, d, self.in_norm.g, self.in_norm.b);
        prof::add(Part::ModelFront, t_front);

        // --- encoder
        let t_layers = prof::now();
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
            if let Some(m) = &layer.mix {
                let o = self.conv_apply(m, &[&h], &mut st.mx[j], true);
                for (hv, ov) in h.iter_mut().zip(&o) {
                    *hv += ov;
                }
                self.conv_module(layer, &mut h, &mut st.cv[j], true);
                self.ffn_half(&layer.ffn2, &mut h, cn);
                layer_norm(&mut h, cn, d, layer.final_norm.g, layer.final_norm.b);
                continue;
            }
            let at = layer.attn.as_ref().unwrap();
            let mut y = vec![0.0f32; cn * d];
            layer_norm_to(&h, &mut y, cn, d, at.norm.g, at.norm.b);
            let mut qkv = vec![0.0f32; cn * 3 * d];
            at.qkv.run(&y, cn, &mut qkv);
            let a = if self.qattn {
                self.attend_q(&qkv, cn, &[&qkv], &mut st.qc[j], &mut st.kpos[j], &kv_valid, st.steps * cn as i64)
            } else {
                self.attend(&qkv, cn, &[&qkv], &mut st.k[j], &mut st.v[j], &mut st.kpos[j], &kv_valid, true)
            };
            let mut o = vec![0.0f32; cn * d];
            at.out.run(&a, cn, &mut o);
            for (hv, ov) in h.iter_mut().zip(&o) {
                *hv += ov;
            }
            self.conv_module(layer, &mut h, &mut st.cv[j], true);
            self.ffn_half(&layer.ffn2, &mut h, cn);
            layer_norm(&mut h, cn, d, layer.final_norm.g, layer.final_norm.b);
        }
        st.valid.copy_from_slice(&kv_valid[kv_valid.len() - l..]);
        prof::add(Part::Layers, t_layers);

        // --- output
        let t_out = prof::now();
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
                        *v = exp(r[k]);
                    }
                    let pp: [f32; 4] = core::array::from_fn(|k| exp(r[N42 + k]));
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
        prof::add(Part::Output, t_out);
        st.steps += 1;
        prof::add(Part::Step, t_step);
    }

    /// x += 0.5 · FFN(x)
    fn ffn_half(&self, f: &Ffn, x: &mut [f32], rows: usize) {
        let d = self.cfg.d_model;
        let mut y = vec![0.0f32; rows * d];
        layer_norm_to(x, &mut y, rows, d, f.norm.g, f.norm.b);
        let mut m = vec![0.0f32; rows * f.l1.dout];
        f.l1.run_act(&y, rows, &mut m, true);
        f.l2.run(&m, rows, &mut y);
        for (xv, yv) in x.iter_mut().zip(&y) {
            *xv += 0.5 * yv;
        }
    }

    /// Multi-head attention of the `rows` queries in `q_src` (a [rows, 3d] qkv block) over the
    /// cached keys followed by the keys of every block in `kv_new`. With `update`, the cache
    /// keeps the last L keys of (cache, first block of kv_new).
    #[allow(clippy::too_many_arguments)]
    fn attend(&self, q_src: &[f32], rows: usize, kv_new: &[&[f32]], kc: &mut [f32], vc: &mut [f32], kpos: &mut usize, kv_valid: &[f32], update: bool) -> Vec<f32> {
        let c = self.cfg;
        let (d, nh) = (c.d_model, c.num_heads);
        let dh = d / nh;
        let half = dh / 2;
        let l = self.left();
        let nk = l + kv_new.len() * rows;
        debug_assert_eq!(kv_valid.len(), nk);
        let scale = 1.0 / sqrtf(dh as f32);
        // a host's exp over a row of scores, or the plain one value by value
        let exp_hook = exp_fn();
        let t0 = prof::now();
        // per head: keys [nk][dp] and values transposed [dh][nkp], on 16-byte boundaries and
        // padded with zeros, so the dot products run on whole aligned blocks of 4
        let dp = dh.next_multiple_of(4);
        let nkp = nk.next_multiple_of(4);
        let mut out = vec![0.0f32; rows * d];
        let kp0 = *kpos;
        let outp = Shared(out.as_mut_ptr());
        assert!(kc.len() >= nh * l * dh && vc.len() >= nh * l * dh);
        let (kca, vca) = (&kc[..], &vc[..]);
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
        let head = |hh: usize| {
            // head hh reads its own [hh·L·dh, (hh+1)·L·dh) of the caches (updated after the
            // jobs: see par2) and writes its own columns of out
            let kh = &kca[hh * l * dh..(hh + 1) * l * dh];
            let vh = &vca[hh * l * dh..(hh + 1) * l * dh];
            let tg = prof::now();
            let mut kb = vec![A16([0.0; 4]); nk * dp / 4];
            let mut vb = vec![A16([0.0; 4]); dh * nkp / 4];
            let mut qb = vec![A16([0.0; 4]); dp / 4];
            let mut pb = vec![A16([0.0; 4]); nkp / 4];
            let keys = as_f32(&mut kb);
            let vt = as_f32(&mut vb);
            // keys: the cache (positions -L..-1, a ring from kp0), then each new block
            for s in 0..l {
                let ps = (kp0 + s) % l;
                rope(&kh[ps * dh..(ps + 1) * dh], s, &mut keys[s * dp..s * dp + dh]);
                for e in 0..dh {
                    vt[e * nkp + s] = vh[ps * dh + e];
                }
            }
            for (bi, blk) in kv_new.iter().enumerate() {
                for t in 0..rows {
                    let s = l + bi * rows + t;
                    let kof = t * 3 * d + d + hh * dh;
                    let vof = t * 3 * d + 2 * d + hh * dh;
                    rope(&blk[kof..kof + dh], s, &mut keys[s * dp..s * dp + dh]);
                    for e in 0..dh {
                        vt[e * nkp + s] = blk[vof + e];
                    }
                }
            }
            let keys = &*keys;
            let vt = &*vt;
            prof::add(Part::AttGather, tg);
            let (mut t_sc, mut t_sum) = (0u64, 0u64);
            for t in 0..rows {
                let ta = prof::now();
                let qof = t * 3 * d + hh * dh;
                let qr = as_f32(&mut qb);
                rope(&q_src[qof..qof + dh], l + t, &mut qr[..dh]);
                for v in qr[..dh].iter_mut() {
                    *v *= scale;
                }
                let qr = &*qr;
                let sc = as_f32(&mut pb);
                let mut m = f32::NEG_INFINITY;
                for s in 0..nk {
                    if kv_valid[s] > 0.5 {
                        sc[s] = dot(qr, &keys[s * dp..(s + 1) * dp]);
                        if sc[s] > m {
                            m = sc[s];
                        }
                    }
                }
                let mut z = 0.0f32;
                if let Some(ex) = exp_hook {
                    // -inf for an empty slot: exp gives 0, as below
                    for s in 0..nk {
                        sc[s] = if kv_valid[s] > 0.5 { sc[s] - m } else { f32::NEG_INFINITY };
                    }
                    ex(&mut sc[..nk]);
                    for &v in &sc[..nk] {
                        z += v;
                    }
                } else {
                    for s in 0..nk {
                        sc[s] = if kv_valid[s] > 0.5 { exp(sc[s] - m) } else { 0.0 };
                        z += sc[s];
                    }
                }
                let iz = 1.0 / z;
                for v in sc[..nk].iter_mut() {
                    *v *= iz;
                }
                let sc = &*sc;
                let tb = prof::now();
                t_sc += tb - ta;
                for e in 0..dh {
                    // SAFETY: t·d + hh·dh + e < rows·d; heads write disjoint columns
                    unsafe { *outp.get().add(t * d + hh * dh + e) = dot(sc, &vt[e * nkp..(e + 1) * nkp]) };
                }
                t_sum += prof::now() - tb;
            }
            prof::add(Part::AttScore, prof::now() - t_sc);
            prof::add(Part::AttSum, prof::now() - t_sum);
        };
        // the heads split between the two jobs
        par2(&|k| {
            for hh in (k..nh).step_by(2) {
                head(hh);
            }
        });
        if update {
            // cache <- last L of (cache, first new block), unrotated: the new rows take the
            // slots of the oldest
            let blk = kv_new[0];
            for hh in 0..nh {
                for t in 0..rows {
                    let s = (kp0 + t) % l;
                    let kof = t * 3 * d + d + hh * dh;
                    let vof = t * 3 * d + 2 * d + hh * dh;
                    kc[(hh * l + s) * dh..(hh * l + s + 1) * dh].copy_from_slice(&blk[kof..kof + dh]);
                    vc[(hh * l + s) * dh..(hh * l + s + 1) * dh].copy_from_slice(&blk[vof..vof + dh]);
                }
            }
            *kpos = (*kpos + rows) % l;
        }
        prof::add(Part::Attend, t0);
        out
    }

    /// RoPE angles for absolute positions base .. base + 2C - 1: cos and sin, `half` each.
    /// The angle of base is taken in double precision, the offsets from the float table.
    fn rope_at(&self, base: i64) -> (Vec<f32>, Vec<f32>) {
        let half = self.rope_freq.len();
        let (l, n) = (self.left(), 2 * self.cfg.chunk);
        let tau = 2.0 * core::f64::consts::PI;
        let mut cs = vec![0.0f32; n * half];
        let mut sn = vec![0.0f32; n * half];
        for (i, &f) in self.rope_freq.iter().enumerate() {
            let a = libm::fmod(base as f64 * f as f64, tau);
            let (cb, sb) = (libm::cos(a), libm::sin(a));
            for o in 0..n {
                let (co, so) = (self.rope_cos[(l + o) * half + i] as f64, self.rope_sin[(l + o) * half + i] as f64);
                cs[o * half + i] = (cb * co - sb * so) as f32;
                sn[o * half + i] = (sb * co + cb * so) as f32;
            }
        }
        (cs, sn)
    }

    /// [`Model::attend`] in int8 on the int8 caches; the queries sit at absolute positions
    /// base.., block bi of `kv_new` at base + bi·rows... Always updates the cache.
    #[allow(clippy::too_many_arguments)]
    fn attend_q(&self, q_src: &[f32], rows: usize, kv_new: &[&[f32]], qc: &mut QCache, kpos: &mut usize, kv_valid: &[f32], base: i64) -> Vec<f32> {
        let c = self.cfg;
        let (d, nh) = (c.d_model, c.num_heads);
        let dh = d / nh;
        let half = dh / 2;
        let dk = dh.next_multiple_of(16);
        let l = self.left();
        let nn = kv_new.len() * rows;
        let nk = l + nn;
        debug_assert_eq!(kv_valid.len(), nk);
        let scale = 1.0 / sqrtf(dh as f32);
        // a host's exp over a row of scores, or the plain one value by value
        let exp_hook = exp_fn();
        let t0 = prof::now();
        let (rc, rs) = self.rope_at(base);
        let rot = |src: &[f32], off: usize, dst: &mut [f32]| {
            let cs = &rc[off * half..(off + 1) * half];
            let sn = &rs[off * half..(off + 1) * half];
            for i in 0..half {
                let (x1, x2) = (src[i], src[half + i]);
                dst[i] = x1 * cs[i] - x2 * sn[i];
                dst[half + i] = x1 * sn[i] + x2 * cs[i];
            }
            if dh % 2 == 1 {
                dst[dh - 1] = src[dh - 1];
            }
        };
        let mut out = vec![0.0f32; rows * d];
        let kp0 = *kpos;
        let outp = Shared(out.as_mut_ptr());
        assert!(qc.k.len() * 16 >= nh * l * dk + 16 && qc.v.len() * 16 >= nh * dh * l + 16 && qc.ks.len() >= nh * l && qc.vs.len() >= nh * l);
        let (kca, kcs, vca, vcs) = (as_i8(&qc.k), &qc.ks[..], as_i8(&qc.v), &qc.vs[..]);
        // the new keys and values of every head, for the cache update after the jobs
        let (kst, vst) = (nn * dk / 16 + 1, (dh * nn).div_ceil(16) + 1);
        let mut knb_all = vec![A16q([0; 16]); nh * kst];
        let mut vnb_all = vec![A16q([0; 16]); nh * vst];
        let mut ksn_all = vec![0.0f32; nh * nn];
        let mut vsn_all = vec![0.0f32; nh * nn];
        let (knp, vnp, ksnp, vsnp) = (Shared(knb_all.as_mut_ptr()), Shared(vnb_all.as_mut_ptr()), Shared(ksn_all.as_mut_ptr()), Shared(vsn_all.as_mut_ptr()));
        let head = |hh: usize| {
            // head hh's part of each cache, read only here (16 more bytes readable after each)
            let (kc, ks, vc, vs) = (&kca[hh * l * dk..(hh + 1) * l * dk + 16], &kcs[hh * l..(hh + 1) * l], &vca[hh * dh * l..(hh + 1) * dh * l + 16], &vcs[hh * l..(hh + 1) * l]);
            let tg = prof::now();
            // the new keys (rotated) and values, int8: keys [nn][dk], values transposed [dh][nn],
            // in this head's part of the buffers made for them (the cache is updated from them
            // after both jobs: see par2)
            // SAFETY: head hh's own parts
            let (knb, vnb, ksn, vsn) = unsafe {
                (
                    core::slice::from_raw_parts_mut(knp.get().add(hh * kst), kst),
                    core::slice::from_raw_parts_mut(vnp.get().add(hh * vst), vst),
                    core::slice::from_raw_parts_mut(ksnp.get().add(hh * nn), nn),
                    core::slice::from_raw_parts_mut(vsnp.get().add(hh * nn), nn),
                )
            };
            let mut tmp = vec![0.0f32; dh];
            let mut vrow = [0i8; 64];
            {
                let kn = as_i8_mut(knb);
                let vn = as_i8_mut(vnb);
                for (bi, blk) in kv_new.iter().enumerate() {
                    for t in 0..rows {
                        let j = bi * rows + t;
                        let kof = t * 3 * d + d + hh * dh;
                        let vof = t * 3 * d + 2 * d + hh * dh;
                        rot(&blk[kof..kof + dh], j, &mut tmp);
                        ksn[j] = quantize_row(&tmp, &mut kn[j * dk..(j + 1) * dk]);
                        vsn[j] = quantize_row(&blk[vof..vof + dh], &mut vrow[..dh]);
                        for e in 0..dh {
                            vn[e * nn + j] = vrow[e];
                        }
                    }
                }
            }
            let kn = as_i8(knb);
            let vn = as_i8(vnb);
            prof::add(Part::AttGather, tg);
            let (mut t_sc, mut t_sum) = (0u64, 0u64);
            let mut qb = vec![A16q([0; 16]); dk / 16 + 1];
            let mut pcb = vec![A16q([0; 16]); l / 16 + 1];
            let mut pnb = vec![A16q([0; 16]); nn / 16 + 1];
            let mut sc = vec![0.0f32; nk];
            let mut pc = vec![0.0f32; l];
            let mut pn = vec![0.0f32; nn];
            let (mut acc_c, mut acc_n) = (vec![0i32; l], vec![0i32; nn]);
            let (mut acc_vc, mut acc_vn) = (vec![0i32; dh], vec![0i32; dh]);
            for t in 0..rows {
                let ta = prof::now();
                let qof = t * 3 * d + hh * dh;
                rot(&q_src[qof..qof + dh], t, &mut tmp);
                for v in tmp.iter_mut() {
                    *v *= scale;
                }
                let sq = quantize_row(&tmp, as_i8_mut(&mut qb));
                let qq = as_i8(&qb);
                // the query against every cached key (in slot order) and every new key at once
                dot_i8_rows(qq, dk, kc, dk, &mut acc_c);
                dot_i8_rows(qq, dk, kn, dk, &mut acc_n);
                let mut m = f32::NEG_INFINITY;
                for s in 0..nk {
                    if kv_valid[s] > 0.5 {
                        sc[s] = if s < l {
                            let ps = (kp0 + s) % l;
                            sq * ks[ps] * acc_c[ps] as f32
                        } else {
                            let j = s - l;
                            sq * ksn[j] * acc_n[j] as f32
                        };
                        if sc[s] > m {
                            m = sc[s];
                        }
                    }
                }
                let mut z = 0.0f32;
                if let Some(ex) = exp_hook {
                    // -inf for an empty slot: exp gives 0, as below
                    for s in 0..nk {
                        sc[s] = if kv_valid[s] > 0.5 { sc[s] - m } else { f32::NEG_INFINITY };
                    }
                    ex(&mut sc[..nk]);
                    for &v in &sc[..nk] {
                        z += v;
                    }
                } else {
                    for s in 0..nk {
                        sc[s] = if kv_valid[s] > 0.5 { exp(sc[s] - m) } else { 0.0 };
                        z += sc[s];
                    }
                }
                // weights times each value row's scale, in cache-slot order, then int8 with one
                // scale for the query
                let iz = 1.0 / z;
                for s in 0..l {
                    let ps = (kp0 + s) % l;
                    pc[ps] = sc[s] * iz * vs[ps];
                }
                for j in 0..nn {
                    pn[j] = sc[l + j] * iz * vsn[j];
                }
                let mx = absmax(&pc).max(absmax(&pn));
                let sp = mx / 127.0;
                let ip = if mx > 0.0 { 1.0 / sp } else { 0.0 };
                {
                    let q = as_i8_mut(&mut pcb);
                    for (qv, v) in q.iter_mut().zip(&pc) {
                        *qv = round_i8(v * ip);
                    }
                    let q = as_i8_mut(&mut pnb);
                    for (qv, v) in q.iter_mut().zip(&pn) {
                        *qv = round_i8(v * ip);
                    }
                }
                let (pq, nq) = (as_i8(&pcb), as_i8(&pnb));
                let tb = prof::now();
                t_sc += tb - ta;
                // the weights against every value row (one per dimension e) at once
                dot_i8_rows(pq, l, vc, l, &mut acc_vc);
                dot_i8_rows(nq, nn, vn, nn, &mut acc_vn);
                for e in 0..dh {
                    let a = acc_vc[e] + acc_vn[e];
                    // SAFETY: t·d + hh·dh + e < rows·d; heads write disjoint columns
                    unsafe { *outp.get().add(t * d + hh * dh + e) = sp * a as f32 };
                }
                t_sum += prof::now() - tb;
            }
            prof::add(Part::AttScore, prof::now() - t_sc);
            prof::add(Part::AttSum, prof::now() - t_sum);
        };
        par2(&|k| {
            for hh in (k..nh).step_by(2) {
                head(hh);
            }
        });
        // the cache: the first block's rows take the slots of the oldest
        for hh in 0..nh {
            let kn = as_i8(&knb_all[hh * kst..(hh + 1) * kst]);
            let vn = as_i8(&vnb_all[hh * vst..(hh + 1) * vst]);
            let (kc, ks) = (&mut as_i8_mut(&mut qc.k)[hh * l * dk..(hh + 1) * l * dk], &mut qc.ks[hh * l..(hh + 1) * l]);
            for t in 0..rows {
                let s = (kp0 + t) % l;
                kc[s * dk..(s + 1) * dk].copy_from_slice(&kn[t * dk..(t + 1) * dk]);
                ks[s] = ksn_all[hh * nn + t];
            }
            let (vc, vs) = (&mut as_i8_mut(&mut qc.v)[hh * dh * l..(hh + 1) * dh * l], &mut qc.vs[hh * l..(hh + 1) * l]);
            for t in 0..rows {
                let s = (kp0 + t) % l;
                for e in 0..dh {
                    vc[e * l + s] = vn[e * nn + t];
                }
                vs[s] = vsn_all[hh * nn + t];
            }
        }
        *kpos = (kp0 + rows) % l;
        prof::add(Part::Attend, t0);
        out
    }

    /// x += ConvModule(x) with the causal depthwise history `cv` [d, K-1]; the history is
    /// advanced only with `advance`.
    fn conv_module(&self, layer: &Layer, x: &mut [f32], cv: &mut [f32], advance: bool) {
        let o = self.conv_apply(&layer.conv, &[x], cv, advance);
        for (xv, ov) in x.iter_mut().zip(&o) {
            *xv += ov;
        }
    }

    /// A conv module over the history `hist` [d, H] then the chunks `xs` (each [chunk, d]):
    /// returns its output for the first chunk's frames (with `m.right` frames of look-ahead
    /// they come from the next chunk: H + chunks·C - (k-1) = C). With `advance`, the history
    /// becomes the last H frames of (history, first chunk).
    fn conv_apply(&self, m: &ConvMod, xs: &[&[f32]], hist: &mut [f32], advance: bool) -> Vec<f32> {
        let c = self.cfg;
        let (d, cn, k) = (c.d_model, c.chunk, m.k);
        let hl = hist.len() / d;
        let w = hl + xs.len() * cn;
        debug_assert_eq!(w - (k - 1), cn);
        let mut y = vec![0.0f32; cn * d];
        let mut p = vec![0.0f32; cn * 2 * d];
        // GLU: first half * sigmoid(second half); into gin [d][H + chunks·C] after the history
        let mut gin = vec![0.0f32; d * w];
        for ch in 0..d {
            gin[ch * w..ch * w + hl].copy_from_slice(&hist[ch * hl..(ch + 1) * hl]);
        }
        let half = d / 2;
        // a host's sigmoid and SiLU over whole buffers, or the plain ones in the jobs
        let (sig_hook, silu_hook) = (sigmoid_fn(), silu_fn());
        let mut gate = if sig_hook.is_some() { vec![0.0f32; cn * d] } else { vec![] };
        for (bi, x) in xs.iter().enumerate() {
            layer_norm_to(x, &mut y, cn, d, m.norm.g, m.norm.b);
            m.pw_in.run(&y, cn, &mut p);
            if let Some(f) = sig_hook {
                for t in 0..cn {
                    gate[t * d..(t + 1) * d].copy_from_slice(&p[t * 2 * d + d..(t + 1) * 2 * d]);
                }
                f(&mut gate);
            }
            let gate = &gate;
            // the channels split between the two jobs (gin is made here: see par2)
            let (gp, p) = (Shared(gin.as_mut_ptr()), &p);
            par2(&move |job| {
                let (c0, c1) = if job == 0 { (0, half) } else { (half, d) };
                for ch in c0..c1 {
                    for t in 0..cn {
                        // SAFETY: channel ch's row of gin; the jobs take disjoint channels
                        let g = if sig_hook.is_some() { gate[t * d + ch] } else { sigmoid(p[t * 2 * d + d + ch]) };
                        unsafe { *gp.get().add(ch * w + hl + bi * cn + t) = p[t * 2 * d + ch] * g };
                    }
                }
            });
        }
        let t0 = prof::now();
        if advance {
            for ch in 0..d {
                hist[ch * hl..(ch + 1) * hl].copy_from_slice(&gin[ch * w + cn..ch * w + cn + hl]);
            }
        }
        {
            let (yp, gin) = (Shared(y.as_mut_ptr()), &gin);
            par2(&move |job| {
                let (c0, c1) = if job == 0 { (0, half) } else { (half, d) };
                // a channel's cn outputs at once, tap by tap: no per-output call, and the
                // taps need no alignment (k is 15 or 48 + 16, not a multiple of 4)
                let mut acc = vec![0.0f32; cn];
                for ch in c0..c1 {
                    let wk = &m.dw_w[ch * k..(ch + 1) * k];
                    let g = &gin[ch * w..(ch + 1) * w];
                    acc.fill(m.dw_b[ch]);
                    for (j, &wj) in wk.iter().enumerate() {
                        for (a, &gv) in acc.iter_mut().zip(&g[j..j + cn]) {
                            *a += wj * gv;
                        }
                    }
                    for (t, &a) in acc.iter().enumerate() {
                        // SAFETY: y[t·d + ch]; the jobs take disjoint channels (y is made here)
                        unsafe { *yp.get().add(t * d + ch) = if silu_hook.is_some() { a } else { silu(a) } };
                    }
                }
            });
        }
        if let Some(f) = silu_hook {
            f(&mut y);
        }
        prof::add(Part::Depthwise, t0);
        let mut o = vec![0.0f32; cn * d];
        m.pw_out.run(&y, cn, &mut o);
        o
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
        if let Some(m) = &layer.mix {
            // the first step has no real pending chunk: its history stays as is
            let o = self.conv_apply(m, &[&xp, &xc], &mut st.mx[j], pv > 0.5);
            for (xv, ov) in xp.iter_mut().zip(&o) {
                *xv += ov;
            }
            self.conv_module(layer, &mut xp, &mut st.cv[j], pv > 0.5);
            self.ffn_half(&layer.ffn2, &mut xp, cn);
            layer_norm(&mut xp, cn, d, layer.final_norm.g, layer.final_norm.b);
            return xp;
        }
        let at = layer.attn.as_ref().unwrap();
        let mut y = vec![0.0f32; cn * d];
        let mut qkv_p = vec![0.0f32; cn * 3 * d];
        let mut qkv_c = vec![0.0f32; cn * 3 * d];
        layer_norm_to(&xp, &mut y, cn, d, at.norm.g, at.norm.b);
        at.qkv.run(&y, cn, &mut qkv_p);
        layer_norm_to(&xc, &mut y, cn, d, at.norm.g, at.norm.b);
        at.qkv.run(&y, cn, &mut qkv_c);
        let mut kv_valid = st.valid_top.clone();
        kv_valid.extend(core::iter::repeat_n(pv, cn));
        kv_valid.extend(core::iter::repeat_n(1.0, cn));
        let a = if self.qattn {
            self.attend_q(&qkv_p, cn, &[&qkv_p, &qkv_c], &mut st.qc[j], &mut st.kpos[j], &kv_valid, (st.steps - 1) * cn as i64)
        } else {
            self.attend(&qkv_p, cn, &[&qkv_p, &qkv_c], &mut st.k[j], &mut st.v[j], &mut st.kpos[j], &kv_valid, true)
        };
        st.valid_top.copy_within(cn.., 0);
        st.valid_top[l - cn..].fill(pv);
        let mut o = vec![0.0f32; cn * d];
        at.out.run(&a, cn, &mut o);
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
