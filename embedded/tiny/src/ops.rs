//! The few operations the model needs, on row-major `f32` slices.

use libm::{expf, logf, sqrtf};

/// `y[t, o] = b[o] + sum_i w[o, i] x[t, i]` for `rows` frames. Each weight row is read once
/// and applied to every frame (one pass over the weights per chunk).
pub fn linear(w: &[f32], b: &[f32], x: &[f32], rows: usize, din: usize, dout: usize, y: &mut [f32]) {
    debug_assert_eq!(w.len(), din * dout);
    for o in 0..dout {
        let wr = &w[o * din..(o + 1) * din];
        for t in 0..rows {
            y[t * dout + o] = b[o] + dot(wr, &x[t * din..(t + 1) * din]);
        }
    }
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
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
    for t in 0..rows {
        let r = &mut x[t * d..(t + 1) * d];
        let mean = r.iter().sum::<f32>() / d as f32;
        let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / sqrtf(var + 1e-5);
        for (i, v) in r.iter_mut().enumerate() {
            *v = (*v - mean) * inv * g[i] + b[i];
        }
    }
}

/// LayerNorm of `x` into `y`.
pub fn layer_norm_to(x: &[f32], y: &mut [f32], rows: usize, d: usize, g: &[f32], b: &[f32]) {
    y[..rows * d].copy_from_slice(&x[..rows * d]);
    layer_norm(y, rows, d, g, b);
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + expf(-x))
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// log-softmax of one row, in place.
pub fn log_softmax(r: &mut [f32]) {
    let m = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let s: f32 = r.iter().map(|v| expf(v - m)).sum();
    let l = m + logf(s);
    for v in r.iter_mut() {
        *v -= l;
    }
}
