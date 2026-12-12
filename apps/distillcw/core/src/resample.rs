//! Stateful resampler to 3200 Hz (port of `deepcw_gui.audio.Resampler`).
//!
//! Windowed-sinc low-pass at the input rate (cutoff 1500 Hz, Blackman window, 8·fs/cutoff
//! taps), then linear interpolation onto the output grid. Blocks of any size give the same
//! output as one long block.

use crate::FS;

pub struct Resampler {
    step: f64,
    h: Option<Vec<f32>>,
    hist: Vec<f32>,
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
            return Self { step, h: None, hist: vec![], pos: 1.0, prev: 0.0 };
        }
        let taps = ((8.0 * fs_in / cutoff) as usize) | 1;
        let m = (taps - 1) as f64;
        let mut h: Vec<f64> = (0..taps)
            .map(|n| {
                let k = n as f64 - (taps / 2) as f64;
                let w = 0.42 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / m).cos()
                    + 0.08 * (4.0 * std::f64::consts::PI * n as f64 / m).cos();
                sinc(2.0 * cutoff / fs_in * k) * w
            })
            .collect();
        let s: f64 = h.iter().sum();
        h.iter_mut().for_each(|v| *v /= s);
        Self {
            step,
            h: Some(h.into_iter().map(|v| v as f32).collect()),
            hist: vec![0.0; taps - 1],
            pos: 1.0,
            prev: 0.0,
        }
    }

    pub fn process(&mut self, x: &[f32]) -> Vec<f32> {
        let Some(h) = &self.h else { return x.to_vec() };
        let taps = h.len();
        let mut z = std::mem::take(&mut self.hist);
        z.extend_from_slice(x);
        // y[i] = sum_j z[i + j] * h[taps-1-j]  (h is symmetric)
        let y: Vec<f32> = (0..x.len())
            .map(|i| z[i..i + taps].iter().zip(h.iter().rev()).map(|(a, b)| a * b).sum())
            .collect();
        self.hist = z[z.len() - (taps - 1)..].to_vec();
        // yy = [prev, y]: index 0 is the previous block's last sample
        let len_yy = y.len() + 1;
        let at = |i: usize| if i == 0 { self.prev } else { y[i - 1] };
        let n_out = ((len_yy as f64 - 1.0 - self.pos) / self.step).floor() as i64 + 1;
        let last = if y.is_empty() { self.prev } else { y[y.len() - 1] };
        if n_out <= 0 {
            self.pos -= y.len() as f64;
            self.prev = last;
            return vec![];
        }
        let mut out = Vec::with_capacity(n_out as usize);
        let mut p = self.pos;
        for k in 0..n_out {
            p = self.pos + self.step * k as f64;
            let i = p.floor() as usize;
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
        out
    }
}

pub(crate) fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}
