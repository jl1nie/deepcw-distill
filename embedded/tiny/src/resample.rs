//! Resampling to 3200 Hz (port of `distillcw_core::resample`, itself a port of
//! `deepcw_gui.audio.Resampler`): a windowed-sinc low-pass at the input rate (cutoff 1500 Hz,
//! Blackman window, 8·fs/cutoff taps), then linear interpolation onto the output grid. Blocks
//! of any size give the same output as one long block. The IC-705's network audio comes at
//! 8 kHz (43 taps), its USB audio at 48 kHz.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use crate::FS;

pub struct Resampler {
    step: f64,
    /// the filter, reversed (it is symmetric, so the same)
    h: Vec<f32>,
    /// the last taps-1 input samples, then the current block
    z: Vec<f32>,
    /// the filtered block
    y: Vec<f32>,
    pos: f64,
    prev: f32,
}

impl Resampler {
    pub fn new(fs_in: f64) -> Self {
        Self::with_cutoff(fs_in, FS as f64, 1500.0)
    }

    pub fn with_cutoff(fs_in: f64, fs_out: f64, cutoff: f64) -> Self {
        let step = fs_in / fs_out;
        if step == 1.0 {
            return Self { step, h: Vec::new(), z: Vec::new(), y: Vec::new(), pos: 1.0, prev: 0.0 };
        }
        let taps = ((8.0 * fs_in / cutoff) as usize) | 1;
        let m = (taps - 1) as f64;
        let mut h: Vec<f64> = (0..taps)
            .map(|n| {
                let k = n as f64 - (taps / 2) as f64;
                let w = 0.42 - 0.5 * libm::cos(2.0 * PI * n as f64 / m) + 0.08 * libm::cos(4.0 * PI * n as f64 / m);
                sinc(2.0 * cutoff / fs_in * k) * w
            })
            .collect();
        let s: f64 = h.iter().sum();
        h.iter_mut().for_each(|v| *v /= s);
        Self { step, h: h.into_iter().rev().map(|v| v as f32).collect(), z: vec![0.0; taps - 1], y: Vec::new(), pos: 1.0, prev: 0.0 }
    }

    /// Resample a block, appending the output to `out`.
    pub fn process(&mut self, x: &[f32], out: &mut Vec<f32>) {
        if self.h.is_empty() {
            out.extend_from_slice(x);
            return;
        }
        let taps = self.h.len();
        self.z.extend_from_slice(x);
        self.y.clear();
        for i in 0..x.len() {
            let mut acc = 0.0f32;
            for (a, b) in self.z[i..i + taps].iter().zip(&self.h) {
                acc += a * b;
            }
            self.y.push(acc);
        }
        self.z.drain(..x.len());
        // yy = [prev, y]: index 0 is the previous block's last sample
        let y = &self.y;
        let len_yy = y.len() + 1;
        let at = |i: usize| if i == 0 { self.prev } else { y[i - 1] };
        let n_out = libm::floor((len_yy as f64 - 1.0 - self.pos) / self.step) as i64 + 1;
        let last = if y.is_empty() { self.prev } else { y[y.len() - 1] };
        if n_out <= 0 {
            self.pos -= y.len() as f64;
            self.prev = last;
            return;
        }
        let mut p = self.pos;
        for k in 0..n_out {
            p = self.pos + self.step * k as f64;
            let i = libm::floor(p) as usize;
            let v = if i + 1 >= len_yy {
                at(len_yy - 1) as f64
            } else {
                let fr = p - i as f64;
                at(i) as f64 * (1.0 - fr) + at(i + 1) as f64 * fr
            };
            out.push(v as f32);
        }
        self.pos = p + self.step - y.len() as f64;
        self.prev = last;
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
