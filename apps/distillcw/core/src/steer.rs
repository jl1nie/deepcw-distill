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
        for (i, &v) in x.iter().enumerate() {
            let ph = self.ph_in + w_in * (i + 1) as f64;
            let c = Complex::new(ph.cos(), -ph.sin()) * v as f64;
            zz.push(Complex::new(c.re as f32, c.im as f32));
        }
        self.ph_in = (self.ph_in + w_in * x.len() as f64).rem_euclid(2.0 * PI);
        let mut y: Vec<Complex<f32>> = Vec::new();
        self.taps.run(&zz, x.len(), &mut y);
        self.hist = zz[zz.len() - (taps - 1)..].to_vec();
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
        let mut h: Vec<Complex<f32>> = self.y_hist.iter().chain(y.iter()).copied().collect();
        self.y_hist = h.split_off(h.len() - FINE);
        let nb = mean.norm_sqr() as f64;
        let w_out = 2.0 * PI * self.out_pitch / FS as f64;
        let out = y
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let ph = self.ph_out + w_out * (i + 1) as f64;
                (c.re as f64 * ph.cos() - c.im as f64 * ph.sin()) as f32
            })
            .collect();
        self.ph_out = (self.ph_out + w_out * x.len() as f64).rem_euclid(2.0 * PI);
        (out, nb)
    }
}
