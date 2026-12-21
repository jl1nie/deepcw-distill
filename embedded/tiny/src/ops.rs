//! The few operations the model needs, on row-major `f32` slices.

use alloc::vec::Vec;
use libm::{logf, sqrtf};

/// `y[t, o] = b[o] + sum_i w[o, i] x[t, i]` for `rows` frames. Each weight row is read once
/// and applied to every frame (one pass over the weights per chunk).
pub fn linear(w: &[f32], b: &[f32], x: &[f32], rows: usize, din: usize, dout: usize, y: &mut [f32]) {
    debug_assert_eq!(w.len(), din * dout);
    // the input on a 16-byte boundary (rows of din floats stay aligned when din % 4 == 0)
    let mut xa: Vec<A16> = alloc::vec![A16([0.0; 4]); (rows * din).div_ceil(4)];
    let xs = as_f32(&mut xa);
    xs[..rows * din].copy_from_slice(&x[..rows * din]);
    let xs = &xs[..rows * din];
    // no device product installed (a PC, the browser): four frames at a time, eight lanes each
    let blocked = DOT.load(core::sync::atomic::Ordering::Relaxed) == 0;
    let done = if blocked { linear4(w, b, xs, rows, din, dout, y) } else { 0 };
    for o in 0..dout {
        let wr = &w[o * din..(o + 1) * din];
        for t in done..rows {
            y[t * dout + o] = b[o] + dot(wr, &xs[t * din..(t + 1) * din]);
        }
    }
}

/// Lanes of [`linear4`]: two NEON or one AVX register per sum.
const L: usize = 8;

/// [`linear`] for the frames in whole groups of four; returns how many it did. Each weight row
/// is read once per four frames, and each of the four sums is kept in `L` lanes, which the
/// compiler maps onto SIMD registers (four scalar sums, as before 2026-12-21, stayed scalar, as
/// floats may not be reordered). The order of the additions is not the device product's, so the
/// results differ from it in the last bits.
fn linear4(w: &[f32], b: &[f32], xs: &[f32], rows: usize, din: usize, dout: usize, y: &mut [f32]) -> usize {
    let main = din / L * L;
    let mut t = 0;
    while t + 4 <= rows {
        let x0 = &xs[t * din..(t + 1) * din];
        let x1 = &xs[(t + 1) * din..(t + 2) * din];
        let x2 = &xs[(t + 2) * din..(t + 3) * din];
        let x3 = &xs[(t + 3) * din..(t + 4) * din];
        for o in 0..dout {
            let wr = &w[o * din..(o + 1) * din];
            let mut a = [[0.0f32; L]; 4];
            for ((((wc, c0), c1), c2), c3) in wr[..main]
                .chunks_exact(L)
                .zip(x0[..main].chunks_exact(L))
                .zip(x1[..main].chunks_exact(L))
                .zip(x2[..main].chunks_exact(L))
                .zip(x3[..main].chunks_exact(L))
            {
                for k in 0..L {
                    a[0][k] += wc[k] * c0[k];
                    a[1][k] += wc[k] * c1[k];
                    a[2][k] += wc[k] * c2[k];
                    a[3][k] += wc[k] * c3[k];
                }
            }
            for (j, (acc, x)) in a.iter().zip([x0, x1, x2, x3]).enumerate() {
                let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
                for i in main..din {
                    s += wr[i] * x[i];
                }
                y[(t + j) * dout + o] = b[o] + s;
            }
        }
        t += 4;
    }
    t
}

/// Four floats on a 16-byte boundary.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct A16(pub [f32; 4]);

pub fn as_f32(v: &mut [A16]) -> &mut [f32] {
    // SAFETY: A16 is four f32 with no padding
    unsafe { core::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut f32, v.len() * 4) }
}

/// A way to run two jobs at once (`job(0)` and `job(1)`, e.g. one per core of the
/// ESP32-S3), returning when both are done; 0 = one after the other.
static PAR2: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

pub type Par2 = fn(&(dyn Fn(usize) + Sync));

pub fn set_par2(f: Par2) {
    PAR2.store(f as usize, core::sync::atomic::Ordering::Relaxed);
}

/// Run `job(0)` and `job(1)`, at once if a [`set_par2`] runner is installed.
///
/// The jobs write only into buffers allocated in the same call, never into ones handed in or
/// kept between steps (the model's state), which on the CoreS3 can sit in PSRAM. This rule
/// dates from the hunt for wrong numbers with both cores at work there; the cause turned out
/// to be esp-dsp's int8 product (cores3/src/main.rs), but with its outputs in internal RAM it
/// went wrong less, and the rule costs little, so it stays.
pub fn par2(job: &(dyn Fn(usize) + Sync)) {
    let f = PAR2.load(core::sync::atomic::Ordering::Relaxed);
    if f != 0 {
        // SAFETY: only set_par2 stores here, from a Par2
        let f: Par2 = unsafe { core::mem::transmute(f) };
        f(job);
    } else {
        job(0);
        job(1);
    }
}

/// A raw pointer the two jobs of [`par2`] share; they write disjoint elements.
#[derive(Clone, Copy)]
pub struct Shared<T>(pub *mut T);
// SAFETY: used only where the jobs touch disjoint elements
unsafe impl<T> Sync for Shared<T> {}
unsafe impl<T> Send for Shared<T> {}

impl<T> Shared<T> {
    /// The pointer (a method, so closures capture the whole `Shared`, not its field).
    #[inline]
    pub fn get(self) -> *mut T {
        self.0
    }
}

/// Sixteen bytes on a 16-byte boundary.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct A16q(pub [i8; 16]);

pub(crate) fn as_i8(v: &[A16q]) -> &[i8] {
    // SAFETY: A16q is 16 i8 with no padding
    unsafe { core::slice::from_raw_parts(v.as_ptr() as *const i8, v.len() * 16) }
}

pub(crate) fn as_i8_mut(v: &mut [A16q]) -> &mut [i8] {
    // SAFETY: as above
    unsafe { core::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut i8, v.len() * 16) }
}

/// A linear layer with int8 weights: symmetric, one scale per output row. Rows are padded
/// with zeros to a multiple of 16 and start on 16-byte boundaries, and the buffer ends with
/// 16 spare bytes (SIMD dot products may read one block past a row).
pub struct QLin {
    w: Vec<A16q>,
    s: Vec<f32>,
    dp: usize,
}

/// Symmetric int8 of `x` into `q` (zeros after x.len()); returns the scale.
/// The largest |x| (plain comparisons: `f32::max` can be a library call on small cores).
/// Without branches: |v| is v's bits without the sign, and non-negative floats order as their
/// bits do, so the largest is an integer maximum (the same value as comparing the floats, for
/// any input but NaN). A chain of float compares and branches cost ~20 cycles a value on the
/// ESP32-S3; this is a load, an and and a max.
#[inline]
pub(crate) fn absmax(x: &[f32]) -> f32 {
    // four running maxima, so an in-order core overlaps the loads
    let mut m = [0u32; 4];
    let mut it = x.chunks_exact(4);
    for c in &mut it {
        for j in 0..4 {
            m[j] = m[j].max(c[j].to_bits() & 0x7fff_ffff);
        }
    }
    for &v in it.remainder() {
        m[0] = m[0].max(v.to_bits() & 0x7fff_ffff);
    }
    f32::from_bits(m[0].max(m[1]).max(m[2].max(m[3])))
}

/// `y` (|y| <= 127.5) rounded half away from zero, as i8: y + 0.5 with y's sign, truncated
/// (no branch; the same as testing y >= 0 for any y but NaN: -0.0 gives 0 either way).
#[inline]
pub(crate) fn round_i8(y: f32) -> i8 {
    let half = f32::from_bits(0x3f00_0000 | (y.to_bits() & 0x8000_0000));
    let r = y + half;
    debug_assert!(r.abs() < 128.5);
    // SAFETY: |r| < 128.5 is finite and in range of i32 (and of i8 after truncation)
    unsafe { r.to_int_unchecked::<i32>() as i8 }
}

#[cfg(test)]
mod quant_tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn absmax_ref(x: &[f32]) -> f32 {
        let mut m = 0.0f32;
        for &v in x {
            let a = if v < 0.0 { -v } else { v };
            if a > m {
                m = a;
            }
        }
        m
    }

    fn round_ref(y: f32) -> i8 {
        let r = if y >= 0.0 { y + 0.5 } else { y - 0.5 };
        r as i32 as i8
    }

    #[test]
    fn branchless_quantization_is_unchanged() {
        let mut seed = 0x9e37_79b9u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        // every half-integer and its neighbours, signed zeros, then random values
        let mut ys: Vec<f32> = vec![0.0, -0.0, 127.5, -127.5, 127.49, -127.49];
        for k in -255..=255 {
            let h = k as f32 * 0.5;
            ys.extend([h, f32::from_bits(h.to_bits().wrapping_add(1)), f32::from_bits(h.to_bits().wrapping_sub(1))]);
        }
        for _ in 0..200_000 {
            ys.push((rnd() as f32 / u32::MAX as f32 - 0.5) * 255.0);
        }
        for &y in ys.iter().filter(|y| y.abs() <= 127.5) {
            assert_eq!(round_i8(y), round_ref(y), "{y} ({:#x})", y.to_bits());
        }
        for _ in 0..2000 {
            let n = 1 + rnd() as usize % 300;
            let x: Vec<f32> = (0..n).map(|_| f32::from_bits(rnd() & 0xbfff_ffff)).filter(|v| v.is_finite()).collect();
            assert_eq!(absmax(&x).to_bits(), absmax_ref(&x).to_bits());
        }
        assert_eq!(absmax(&[-0.0, 0.0]).to_bits(), 0);
        // quantize_row against the plain loop, for lengths with every remainder
        for n in 1..70 {
            let x: Vec<f32> = (0..n).map(|_| (rnd() as f32 / u32::MAX as f32 - 0.5) * 7.0).collect();
            let mut q = vec![0i8; n + 16];
            let s = quantize_row(&x, &mut q);
            let m = absmax_ref(&x);
            let inv = 1.0 / (m / 127.0);
            assert_eq!(s.to_bits(), (m / 127.0).to_bits());
            for i in 0..n {
                assert_eq!(q[i], round_ref(x[i] * inv), "n {n}, i {i}");
            }
            assert!(q[n..].iter().all(|&v| v == 0));
        }
    }
}

pub(crate) fn quantize_row(x: &[f32], q: &mut [i8]) -> f32 {
    let m = absmax(x);
    if m == 0.0 {
        q.fill(0);
        return 0.0;
    }
    let s = m / 127.0;
    let inv = 1.0 / s;
    // |v·inv| <= 127 by the choice of s; round half away from zero. Four at a time, so an
    // in-order core overlaps one value's multiply, add and conversion with the others'.
    let n4 = x.len() / 4 * 4;
    for (qc, xc) in q[..n4].chunks_exact_mut(4).zip(x[..n4].chunks_exact(4)) {
        let y = [xc[0] * inv, xc[1] * inv, xc[2] * inv, xc[3] * inv];
        let h = y.map(|v| f32::from_bits(0x3f00_0000 | (v.to_bits() & 0x8000_0000)));
        let r = [y[0] + h[0], y[1] + h[1], y[2] + h[2], y[3] + h[3]];
        for j in 0..4 {
            // SAFETY: |r| < 128.5, finite (as round_i8)
            qc[j] = unsafe { r[j].to_int_unchecked::<i32>() } as i8;
        }
    }
    for (qv, v) in q[n4..x.len()].iter_mut().zip(&x[n4..]) {
        *qv = round_i8(v * inv);
    }
    q[x.len()..].fill(0);
    s
}

impl QLin {
    pub fn new(w: &[f32], din: usize, dout: usize) -> Self {
        let dp = din.next_multiple_of(16);
        let mut buf = alloc::vec![A16q([0; 16]); dout * dp / 16 + 1];
        let mut s = Vec::with_capacity(dout);
        let q = as_i8_mut(&mut buf);
        for o in 0..dout {
            s.push(quantize_row(&w[o * din..(o + 1) * din], &mut q[o * dp..(o + 1) * dp]));
        }
        Self { w: buf, s, dp }
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        self.w.len() * 16 + self.s.len() * 4
    }

    /// As [`linear`]; each input row is quantized with its own scale. With `act_silu`, the
    /// outputs go through SiLU (in the same two jobs).
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, b: &[f32], x: &[f32], rows: usize, din: usize, dout: usize, y: &mut [f32], act_silu: bool) {
        let dp = self.dp;
        let tq = crate::prof::now();
        let mut xa = alloc::vec![A16q([0; 16]); rows * dp / 16 + 1];
        let mut sx = alloc::vec![0.0f32; rows];
        {
            // the rows split between the two jobs
            let (xp, sp) = (Shared(as_i8_mut(&mut xa).as_mut_ptr()), Shared(sx.as_mut_ptr()));
            let half = rows / 2;
            par2(&move |k| {
                let (t0, t1) = if k == 0 { (0, half) } else { (half, rows) };
                for t in t0..t1 {
                    // SAFETY: row t of xq (dp bytes) and sx[t]; the jobs take disjoint rows
                    let q = unsafe { core::slice::from_raw_parts_mut(xp.get().add(t * dp), dp) };
                    let s = quantize_row(&x[t * din..(t + 1) * din], q);
                    unsafe { *sp.get().add(t) = s };
                }
            });
        }
        let xq = as_i8(&xa);
        let wq = as_i8(&self.w);
        assert!(y.len() >= rows * dout && b.len() >= dout);
        // the jobs' output, copied into y afterwards (see par2)
        let mut out = alloc::vec![0.0f32; rows * dout];
        let yp = Shared(out.as_mut_ptr());
        let sx = &sx;
        let mid = dout / 2;
        // a host's SiLU over the whole output afterwards, or the plain one in the jobs
        let silu_after = if act_silu { silu_fn() } else { None };
        let act_silu = act_silu && silu_after.is_none();
        crate::prof::add(crate::prof::Part::LinQuant, tq);
        let td = crate::prof::now();
        // the output rows split in two halves, one per job
        par2(&move |k| {
            let (o0, o1) = if k == 0 { (0, mid) } else { (mid, dout) };
            // a weight row against every input row at once (sums per row in `acc`)
            let mut acc = alloc::vec![0i32; rows];
            for o in o0..o1 {
                // the row and the 16 bytes after it (the next row, or the buffer's spare block)
                let wr = &wq[o * dp..(o + 1) * dp + 16];
                let so = self.s[o];
                dot_i8_rows(wr, dp, xq, dp, &mut acc);
                for t in 0..rows {
                    let v = b[o] + so * sx[t] * acc[t] as f32;
                    let v = if act_silu { silu(v) } else { v };
                    // SAFETY: t·dout + o < rows·dout = out.len(); the halves write disjoint o
                    unsafe { *yp.get().add(t * dout + o) = v };
                }
            }
        });
        if let Some(f) = silu_after {
            f(&mut out);
        }
        y[..rows * dout].copy_from_slice(&out);
        crate::prof::add(crate::prof::Part::LinDot, td);
    }
}

/// A faster int8 dot product a device can install (`a.len() == b.len()`, a multiple of 16,
/// both 16-aligned, and 16 readable bytes after each); 0 = none.
static DOT_I8: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

pub fn set_dot_i8(f: fn(&[i8], &[i8]) -> i32) {
    DOT_I8.store(f as usize, core::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn dot_i8_fn() -> fn(&[i8], &[i8]) -> i32 {
    let f = DOT_I8.load(core::sync::atomic::Ordering::Relaxed);
    if f != 0 {
        // SAFETY: only set_dot_i8 stores here, from a `fn(&[i8], &[i8]) -> i32`
        unsafe { core::mem::transmute::<usize, fn(&[i8], &[i8]) -> i32>(f) }
    } else {
        dot_i8_plain
    }
}

/// One int8 vector against many rows: `out[t] = a · b[t·stride..t·stride + a.len()]`. A
/// device may install a faster one ([`set_dot_i8_rows`]); it is called only when `a.len()`
/// and `stride` are multiples of 16, `a` and `b` are 16-aligned, `out` is not empty, and 16
/// bytes are readable after `a` and after the last row.
pub type DotRows = fn(&[i8], &[i8], usize, &mut [i32]);

static DOT_I8_ROWS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

pub fn set_dot_i8_rows(f: DotRows) {
    DOT_I8_ROWS.store(f as usize, core::sync::atomic::Ordering::Relaxed);
}

/// Back to one [`set_dot_i8`] product per row.
pub fn clear_dot_i8_rows() {
    DOT_I8_ROWS.store(0, core::sync::atomic::Ordering::Relaxed);
}

/// `out[t] = a · b[t·stride..]` (see [`DotRows`]); the same sums whichever way they are made.
/// `a` must have 16 readable bytes after its `a.len()` for the fast path: pass a slice that
/// includes them (`a_ext`), with `n` the vector's length.
pub(crate) fn dot_i8_rows(a_ext: &[i8], n: usize, b: &[i8], stride: usize, out: &mut [i32]) {
    let rows = out.len();
    if rows == 0 {
        return;
    }
    let f = DOT_I8_ROWS.load(core::sync::atomic::Ordering::Relaxed);
    let fast = f != 0
        && n > 0
        && n % 16 == 0
        && stride % 16 == 0
        && a_ext.len() >= n + 16
        && b.len() >= (rows - 1) * stride + n + 16
        && (a_ext.as_ptr() as usize | b.as_ptr() as usize) % 16 == 0;
    if fast {
        // SAFETY: only set_dot_i8_rows stores here, from a DotRows
        let f: DotRows = unsafe { core::mem::transmute(f) };
        f(&a_ext[..n], b, stride, out);
    } else {
        let d = dot_i8_fn();
        for (t, o) in out.iter_mut().enumerate() {
            *o = d(&a_ext[..n], &b[t * stride..t * stride + n]);
        }
    }
}

pub fn dot_i8_plain(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

/// A faster dot product a device can install (e.g. esp-dsp's on the ESP32-S3); 0 = none.
static DOT: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// SiLU over a slice, as faster code a host can install ([`set_silu`]); 0 = none.
static SILU: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Use `f` for the SiLU after the int8 linear layers: `v = silu(v)` for every value, with the
/// same results as [`silu`] (the hook changes the speed only). Without it the SiLU is taken
/// inside the layer's jobs, as before.
pub fn set_silu(f: fn(&mut [f32])) {
    SILU.store(f as usize, core::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn silu_fn() -> Option<fn(&mut [f32])> {
    hook(&SILU)
}

/// `exp` and `sigmoid` over a slice, as a host can install them ([`set_exp`], [`set_sigmoid`]).
static EXP: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
static SIGMOID: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Use `f` for the attention's softmax: `v = exp(v)` for every value, with the same results as
/// [`exp`]. Without it the model takes `exp` value by value, as before.
pub fn set_exp(f: fn(&mut [f32])) {
    EXP.store(f as usize, core::sync::atomic::Ordering::Relaxed);
}

/// Use `f` for the convolution module's GLU: `v = sigmoid(v)` for every value, with the same
/// results as [`sigmoid`].
pub fn set_sigmoid(f: fn(&mut [f32])) {
    SIGMOID.store(f as usize, core::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn exp_fn() -> Option<fn(&mut [f32])> {
    hook(&EXP)
}

pub(crate) fn sigmoid_fn() -> Option<fn(&mut [f32])> {
    hook(&SIGMOID)
}

fn hook(h: &core::sync::atomic::AtomicUsize) -> Option<fn(&mut [f32])> {
    let f = h.load(core::sync::atomic::Ordering::Relaxed);
    // SAFETY: only set_silu, set_exp and set_sigmoid store in these, from a `fn(&mut [f32])`
    (f != 0).then(|| unsafe { core::mem::transmute::<usize, fn(&mut [f32])>(f) })
}

/// Use `f` for every dot product of the model (`a.len() == b.len()`).
pub fn set_dot(f: fn(&[f32], &[f32]) -> f32) {
    DOT.store(f as usize, core::sync::atomic::Ordering::Relaxed);
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let f = DOT.load(core::sync::atomic::Ordering::Relaxed);
    if f != 0 {
        // SAFETY: only set_dot stores here, from a `fn(&[f32], &[f32]) -> f32`
        let f: fn(&[f32], &[f32]) -> f32 = unsafe { core::mem::transmute(f) };
        return f(a, b);
    }
    dot_lanes(a, b)
}

/// The product in `L` lanes (SIMD registers), for a PC or the browser; the device's own is
/// installed with [`set_dot`].
#[inline]
pub fn dot_lanes(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len()) / L * L;
    let mut acc = [0.0f32; L];
    for (ac, bc) in a[..n].chunks_exact(L).zip(b[..n].chunks_exact(L)) {
        for k in 0..L {
            acc[k] += ac[k] * bc[k];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for i in n..a.len() {
        s += a[i] * b[i];
    }
    s
}


/// LayerNorm over the last axis (eps 1e-5), in place, for `rows` rows of `d`.
pub fn layer_norm(x: &mut [f32], rows: usize, d: usize, g: &[f32], b: &[f32]) {
    let t0 = crate::prof::now();
    for t in 0..rows {
        let r = &mut x[t * d..(t + 1) * d];
        let mean = r.iter().sum::<f32>() / d as f32;
        let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / sqrtf(var + 1e-5);
        for (i, v) in r.iter_mut().enumerate() {
            *v = (*v - mean) * inv * g[i] + b[i];
        }
    }
    crate::prof::add(crate::prof::Part::Norm, t0);
}

/// LayerNorm of `x` into `y`.
pub fn layer_norm_to(x: &[f32], y: &mut [f32], rows: usize, d: usize, g: &[f32], b: &[f32]) {
    y[..rows * d].copy_from_slice(&x[..rows * d]);
    layer_norm(y, rows, d, g, b);
}

/// e^x in single precision only (libm's expf works in double, which the ESP32-S3 does in
/// software): x = k·ln2 + r with |r| <= ln2/2, e^r by its Taylor series to r^6 (relative
/// error about 2e-7), times 2^k.
#[inline]
pub fn exp(x: f32) -> f32 {
    if x < -87.3 {
        return 0.0;
    }
    if x > 88.7 {
        return f32::INFINITY;
    }
    if x.is_nan() {
        return x;
    }
    const LOG2E: f32 = core::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let y = x * LOG2E;
    let k = (if y >= 0.0 { y + 0.5 } else { y - 0.5 }) as i32;
    let kf = k as f32;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    if k > 127 {
        p * f32::from_bits(254 << 23) * f32::from_bits(((k - 127 + 127) as u32) << 23)
    } else {
        p * f32::from_bits(((k + 127) as u32) << 23)
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// log-softmax of one row, in place.
pub fn log_softmax(r: &mut [f32]) {
    let m = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let s: f32 = r.iter().map(|v| exp(v - m)).sum();
    let l = m + logf(s);
    for v in r.iter_mut() {
        *v -= l;
    }
}
