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
    for o in 0..dout {
        let wr = &w[o * din..(o + 1) * din];
        for t in 0..rows {
            y[t * dout + o] = b[o] + dot(wr, &xs[t * din..(t + 1) * din]);
        }
    }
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
#[inline]
pub(crate) fn absmax(x: &[f32]) -> f32 {
    let mut m = 0.0f32;
    for &v in x {
        let a = if v < 0.0 { -v } else { v };
        if a > m {
            m = a;
        }
    }
    m
}

/// `y` (|y| <= 127.5) rounded half away from zero, as i8.
#[inline]
pub(crate) fn round_i8(y: f32) -> i8 {
    let r = if y >= 0.0 { y + 0.5 } else { y - 0.5 };
    debug_assert!(r.abs() < 128.5);
    // SAFETY: |r| < 128.5 is finite and in range of i32 (and of i8 after truncation)
    unsafe { r.to_int_unchecked::<i32>() as i8 }
}

pub(crate) fn quantize_row(x: &[f32], q: &mut [i8]) -> f32 {
    let m = absmax(x);
    if m == 0.0 {
        q.fill(0);
        return 0.0;
    }
    let s = m / 127.0;
    let inv = 1.0 / s;
    for (qv, v) in q.iter_mut().zip(x) {
        // |v·inv| <= 127 by the choice of s; round half away from zero
        let y = v * inv;
        *qv = round_i8(y);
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
        let f = dot_i8_fn();
        assert!(y.len() >= rows * dout && b.len() >= dout);
        // the jobs' output, copied into y afterwards (see par2)
        let mut out = alloc::vec![0.0f32; rows * dout];
        let yp = Shared(out.as_mut_ptr());
        let sx = &sx;
        let mid = dout / 2;
        crate::prof::add(crate::prof::Part::LinQuant, tq);
        let td = crate::prof::now();
        // the output rows split in two halves, one per job
        par2(&move |k| {
            let (o0, o1) = if k == 0 { (0, mid) } else { (mid, dout) };
            for o in o0..o1 {
                let wr = &wq[o * dp..(o + 1) * dp];
                let so = self.s[o];
                for t in 0..rows {
                    let v = b[o] + so * sx[t] * f(wr, &xq[t * dp..(t + 1) * dp]) as f32;
                    let v = if act_silu { silu(v) } else { v };
                    // SAFETY: t·dout + o < rows·dout = out.len(); the halves write disjoint o
                    unsafe { *yp.get().add(t * dout + o) = v };
                }
            }
        });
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

pub fn dot_i8_plain(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

/// A faster dot product a device can install (e.g. esp-dsp's on the ESP32-S3); 0 = none.
static DOT: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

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
    dot_plain(a, b)
}

#[inline]
pub fn dot_plain(a: &[f32], b: &[f32]) -> f32 {
    // four partial sums: lets the compiler keep several multiply-adds in flight
    let n = a.len();
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    while i < n {
        s0 += a[i] * b[i];
        i += 1;
    }
    (s0 + s1) + (s2 + s3)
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
