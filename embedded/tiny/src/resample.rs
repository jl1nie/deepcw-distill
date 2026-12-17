//! Resampling to 3200 Hz (port of `distillcw_core::resample`, itself a port of
//! `deepcw_gui.audio.Resampler`): each output sample is the input low-passed (windowed sinc,
//! cutoff 1500 Hz, Blackman window over 8·fs/cutoff taps) evaluated at the output's own
//! instant, from a table of L phase filters picked by integer arithmetic (fs_in/fs_out is
//! rational: 8000/3200 = 5/2, so L = 2 and 44 coefficients each). Until 2026-12-17 the
//! low-passed signal was interpolated linearly, which left an image of a strong tone f at
//! 1600 − f Hz (−30 dB for 900 Hz) with the 8 kHz network audio. Blocks of any size give the
//! same output as one long block. The IC-705's network audio comes at 8 kHz, its USB audio at
//! 48 kHz. Per output sample: taps + 1 products (44 at 8 kHz, 3200 times a second).

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use crate::FS;

/// Phases tried for a rational ratio; past this, the nearest of this many.
const MAX_PHASES: i64 = 256;

pub struct Resampler {
    /// empty: fs_in is already 3200 Hz
    table: Vec<f32>,
    taps1: usize,
    l: i64,
    p: i64,
    c: i64,
    /// input samples from absolute index `base`
    buf: Vec<f32>,
    base: i64,
    n: i64,
    k: i64,
}

impl Resampler {
    pub fn new(fs_in: f64) -> Self {
        Self::with_cutoff(fs_in, FS as f64, 1500.0)
    }

    pub fn with_cutoff(fs_in: f64, fs_out: f64, cutoff: f64) -> Self {
        let step = fs_in / fs_out;
        if step == 1.0 {
            return Self { table: Vec::new(), taps1: 0, l: 1, p: 1, c: 0, buf: Vec::new(), base: 0, n: 0, k: 0 };
        }
        let taps = ((8.0 * fs_in / cutoff) as usize) | 1;
        let c = (taps / 2) as i64;
        let l = (1..=MAX_PHASES)
            .find(|&l| libm::fabs(step * l as f64 - libm::round(step * l as f64)) < 1e-9)
            .unwrap_or(MAX_PHASES);
        let p = libm::round(step * l as f64) as i64;
        let taps1 = taps + 1;
        let mut table = Vec::with_capacity(l as usize * taps1);
        for ph in 0..l {
            let row: Vec<f64> = (0..taps1)
                .map(|m| {
                    let t = ph as f64 / l as f64 + c as f64 - m as f64;
                    if libm::fabs(t) > c as f64 {
                        return 0.0;
                    }
                    let w = 0.42 + 0.5 * libm::cos(PI * t / c as f64) + 0.08 * libm::cos(2.0 * PI * t / c as f64);
                    sinc(2.0 * cutoff / fs_in * t) * w
                })
                .collect();
            let s: f64 = row.iter().sum();
            table.extend(row.iter().map(|v| (v / s) as f32));
        }
        Self { table, taps1, l, p, c, buf: vec![0.0; 2 * c as usize], base: -2 * c, n: 0, k: 0 }
    }

    /// Resample a block, appending the output to `out`.
    pub fn process(&mut self, x: &[f32], out: &mut Vec<f32>) {
        if self.table.is_empty() {
            out.extend_from_slice(x);
            return;
        }
        self.buf.extend_from_slice(x);
        self.n += x.len() as i64;
        let (l, p, c) = (self.l, self.p, self.c);
        loop {
            let num = self.k * p - c * l;
            let i = num.div_euclid(l);
            if i + c + 1 > self.n - 1 {
                break;
            }
            let ph = num.rem_euclid(l) as usize;
            let first = (i - c - self.base) as usize;
            let row = &self.table[ph * self.taps1..(ph + 1) * self.taps1];
            let mut acc = 0.0f32;
            for (a, b) in self.buf[first..first + self.taps1].iter().zip(row) {
                acc += a * b;
            }
            out.push(acc);
            self.k += 1;
        }
        // keep what the next output needs
        let next = (self.k * p - c * l).div_euclid(l) - c;
        let drop = next - self.base;
        if drop > 0 {
            self.buf.drain(..drop as usize);
            self.base += drop;
        }
    }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = PI * x;
        libm::sin(px) / px
    }
}
