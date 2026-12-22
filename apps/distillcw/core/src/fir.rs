//! Complex samples through a real FIR, eight outputs at a time.
//!
//! `out[i] = Σ_k z[i + off[k]] · c[k]`, summed in the order of `k` from zero, exactly as one
//! output at a time does it (`acc = acc + z · c`, in f32): every output keeps its own sum in its
//! own order, and only the outputs run side by side, so the compiler puts them in SIMD lanes and
//! the results stay the same to the bit.

use num_complex::Complex32;

/// A filter's taps in the order they are summed: `(offset into the window, coefficient)`.
#[derive(Clone, Debug)]
pub struct Taps {
    off: Vec<usize>,
    c: Vec<f32>,
}

impl Taps {
    /// From the order of summation.
    pub fn new(order: impl IntoIterator<Item = (usize, f32)>) -> Self {
        let (off, c) = order.into_iter().unzip();
        Self { off, c }
    }

    /// The window each output reads, past its first sample.
    pub fn span(&self) -> usize {
        self.off.iter().max().map_or(0, |m| m + 1)
    }

    /// `n` outputs from `z` (which must hold `n - 1 + span()` samples) appended to `out`.
    pub fn run(&self, z: &[Complex32], n: usize, out: &mut Vec<Complex32>) {
        if n == 0 {
            return;
        }
        assert!(z.len() + 1 >= n + self.span());
        // SAFETY: Complex32 is repr(C) { re: f32, im: f32 }
        let zf = unsafe { std::slice::from_raw_parts(z.as_ptr() as *const f32, z.len() * 2) };
        out.reserve(n);
        let mut i = 0;
        while i + 8 <= n {
            let mut acc = [0.0f32; 16];
            for (&o, &c) in self.off.iter().zip(&self.c) {
                let s = &zf[2 * (i + o)..2 * (i + o) + 16];
                for m in 0..16 {
                    acc[m] += s[m] * c;
                }
            }
            for j in 0..8 {
                out.push(Complex32::new(acc[2 * j], acc[2 * j + 1]));
            }
            i += 8;
        }
        for i in i..n {
            let mut acc = Complex32::new(0.0, 0.0);
            for (&o, &c) in self.off.iter().zip(&self.c) {
                acc += z[i + o] * c;
            }
            out.push(acc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_as_one_at_a_time() {
        let mut x = 7u32;
        let mut r = || {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        let h: Vec<f32> = (0..63).map(|_| r()).collect();
        let z: Vec<Complex32> = (0..300).map(|_| Complex32::new(r(), r())).collect();
        let t = h.len();
        // oldest sample first, the taps reversed (Steer's order)
        let fwd = Taps::new((0..t).map(|k| (k, h[t - 1 - k])));
        // newest sample first (the sub-band filter's order)
        let back = Taps::new((0..t).map(|k| (t - 1 - k, h[t - 1 - k])));
        for n in [0usize, 1, 7, 8, 9, 100, 238] {
            let mut a = vec![];
            fwd.run(&z, n, &mut a);
            let mut b = vec![];
            back.run(&z, n, &mut b);
            for i in 0..n {
                let e = z[i..i + t].iter().zip(h.iter().rev()).fold(Complex32::new(0.0, 0.0), |acc, (a, &b)| acc + a * b);
                assert_eq!(a[i], e, "fwd n {n} i {i}");
                let mut e = Complex32::new(0.0, 0.0);
                for (hh, v) in h.iter().rev().zip(z[i..i + t].iter().rev()) {
                    e += *v * *hh;
                }
                assert_eq!(b[i], e, "back n {n} i {i}");
            }
        }
    }
}
