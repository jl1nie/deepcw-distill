//! Channel filter (port of `deepcw_distill.qsosim.Steer`): mix the station at `f` to 0 Hz,
//! linear-phase FIR low-pass of half-width `bw` (a band-pass of 2·bw around it), mix up to
//! `out_pitch`. Phase-continuous, so `f` may be retuned between blocks (AFC).

use num_complex::Complex;
use std::f64::consts::PI;

use crate::FS;

pub struct Steer {
    pub f: f64,
    out_pitch: f64,
    h: Vec<f32>,
    /// `h` in the order the products are summed (oldest sample first, the taps reversed)
    taps: crate::fir::Taps,
    hist: Vec<Complex<f32>>,
    ph_in: f64,
    ph_out: f64,
    /// group delay of the filter, s
    pub delay: f64,
    /// the mean of |y|^2 over the last `process` call (incoherent: a carrier off the channel's
    /// frequency within the filter loses nothing, as it does in `process`'s coherent mean)
    pub power: f64,
    /// every `FINE` samples of the last `process` call: (the index in it the block ends at, mean
    /// |y|^2, sum of y[n]·conj(y[n-FINE])): a carrier's level and its offset from `f` (the
    /// phasor turns 2π·df·FINE/FS a block), to tell the station from another in the filter
    pub fine: Vec<(usize, f32, Complex<f32>)>,
    /// the last `FINE` outputs, and the block being summed (samples, power, phasor)
    y_hist: Vec<Complex<f32>>,
    acc: (usize, f32, Complex<f32>),
    /// the filter's output of the last call (kept for its allocation)
    y: Vec<Complex<f32>>,
}

/// `e^{j·(ph + w)}, e^{j·2(ph + w)}...`: a phasor turned by `e^{j·w}` each sample. Started
/// from `sin`/`cos` of the exact phase at every block, so the error of the products (about
/// 1e-16 a step in f64) stays near 1e-13 over a block; a `sin`/`cos` per sample cost more than
/// the rest of the mixing.
fn rotator(ph: f64, w: f64) -> (Complex<f64>, Complex<f64>) {
    let p = ph + w;
    (Complex::new(p.cos(), p.sin()), Complex::new(w.cos(), w.sin()))
}

/// Samples in a `fine` block: 5 ms at 3200 Hz, offsets to ±160 Hz unambiguous.
pub const FINE: usize = 16;

impl Steer {
    /// What white noise of unit variance in the audio gives in `power`: the sum of h^2.
    pub fn noise_gain(&self) -> f64 {
        self.h.iter().map(|&v| (v as f64) * (v as f64)).sum()
    }

    pub fn new(f: f64, bw: f64, out_pitch: f64) -> Self {
        let taps = 63.max(((4.0 * FS as f64 / (2.0 * bw)) as usize) | 1);
        let m = (taps - 1) as f64;
        let mut h: Vec<f64> = (0..taps)
            .map(|n| {
                let k = n as f64 - m / 2.0;
                let w = 0.54 - 0.46 * (2.0 * PI * n as f64 / m).cos();
                crate::resample::sinc(2.0 * bw / FS as f64 * k) * w
            })
            .collect();
        let s: f64 = h.iter().sum();
        h.iter_mut().for_each(|v| *v /= s);
        Self {
            f,
            out_pitch,
            taps: crate::fir::Taps::new((0..taps).map(|k| (k, h[taps - 1 - k] as f32))),
            h: h.into_iter().map(|v| v as f32).collect(),
            hist: vec![Complex::new(0.0, 0.0); taps - 1],
            ph_in: 0.0,
            ph_out: 0.0,
            delay: m / 2.0 / FS as f64,
            power: 0.0,
            fine: vec![],
            y_hist: vec![Complex::new(0.0, 0.0); FINE],
            acc: (0, 0.0, Complex::new(0.0, 0.0)),
            y: vec![],
        }
    }

    /// Returns the steered audio and the power of the station's own carrier in this block.
    pub fn process(&mut self, x: &[f32]) -> (Vec<f32>, f64) {
        if x.is_empty() {
            return (vec![], 0.0);
        }
        let taps = self.h.len();
        let mut zz = std::mem::take(&mut self.hist);
        zz.reserve(x.len());
        let w_in = 2.0 * PI * self.f / FS as f64;
        // e^{-j·ph} at ph = ph_in + w_in·(i + 1)
        let (mut r, step) = rotator(-self.ph_in, -w_in);
        for &v in x {
            let c = r * v as f64;
            zz.push(Complex::new(c.re as f32, c.im as f32));
            r *= step;
        }
        self.ph_in = (self.ph_in + w_in * x.len() as f64).rem_euclid(2.0 * PI);
        let mut y = std::mem::take(&mut self.y);
        y.clear();
        self.taps.run(&zz, x.len(), &mut y);
        zz.drain(..zz.len() - (taps - 1));
        self.hist = zz;
        let mean = y.iter().fold(Complex::new(0.0f32, 0.0f32), |a, b| a + b) / y.len() as f32;
        self.power = y.iter().map(|c| c.norm_sqr() as f64).sum::<f64>() / y.len() as f64;
        self.fine.clear();
        for (i, &c) in y.iter().enumerate() {
            let back = if i >= FINE { y[i - FINE] } else { self.y_hist[i] };
            self.acc.0 += 1;
            self.acc.1 += c.norm_sqr();
            self.acc.2 += c * back.conj();
            if self.acc.0 == FINE {
                self.fine.push((i + 1, self.acc.1 / FINE as f32, self.acc.2));
                self.acc = (0, 0.0, Complex::new(0.0, 0.0));
            }
        }
        // y_hist[i] holds the output FINE before the next call's i-th
        if y.len() >= FINE {
            self.y_hist.copy_from_slice(&y[y.len() - FINE..]);
        } else {
            self.y_hist.rotate_left(y.len());
            let k = FINE - y.len();
            self.y_hist[k..].copy_from_slice(&y);
        }
        let nb = mean.norm_sqr() as f64;
        let w_out = 2.0 * PI * self.out_pitch / FS as f64;
        // Re(y · e^{j·ph}) at ph = ph_out + w_out·(i + 1)
        let (mut r, step) = rotator(self.ph_out, w_out);
        let out = y
            .iter()
            .map(|c| {
                let v = (c.re as f64 * r.re - c.im as f64 * r.im) as f32;
                r *= step;
                v
            })
            .collect();
        self.ph_out = (self.ph_out + w_out * x.len() as f64).rem_euclid(2.0 * PI);
        self.y = y;
        (out, nb)
    }
}
