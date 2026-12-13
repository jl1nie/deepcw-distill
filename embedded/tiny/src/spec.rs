//! Spectrogram frames as the audio arrives (3200 Hz): frame i is centred on sample 48·i,
//! periodic Hann window of 256, magnitudes of bins 32..=96 (400–1200 Hz). The 128 samples
//! before the start count as zeros. Same frames as `distillcw_core::decoder`.

use alloc::vec;
use alloc::vec::Vec;
use libm::{cos, sin, sqrtf};

pub const FFT: usize = 256;
pub const HOP: usize = 48;
pub const BIN0: usize = 32;
pub const BINS: usize = 65;

pub struct Frames {
    buf: Vec<f32>,
    /// stream index of buf[0]
    off: i64,
    next: i64,
    window: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Default for Frames {
    fn default() -> Self {
        Self::new()
    }
}

impl Frames {
    pub fn new() -> Self {
        let tau = 2.0 * core::f64::consts::PI;
        Self {
            buf: vec![0.0; FFT / 2],
            off: -(FFT as i64) / 2,
            next: 0,
            window: (0..FFT).map(|n| (0.5 - 0.5 * cos(tau * n as f64 / FFT as f64)) as f32).collect(),
            cos: (0..FFT).map(|m| cos(tau * m as f64 / FFT as f64) as f32).collect(),
            sin: (0..FFT).map(|m| sin(tau * m as f64 / FFT as f64) as f32).collect(),
        }
    }

    /// Append audio; `f` gets each new frame (65 magnitudes) in order.
    pub fn push(&mut self, x: &[f32], mut f: impl FnMut(&[f32; BINS])) {
        self.buf.extend_from_slice(x);
        let mut w = [0.0f32; FFT];
        while self.next * HOP as i64 + (FFT / 2) as i64 <= self.off + self.buf.len() as i64 {
            let st = (self.next * HOP as i64 - (FFT / 2) as i64 - self.off) as usize;
            for (k, v) in w.iter_mut().enumerate() {
                *v = self.buf[st + k] * self.window[k];
            }
            // only 65 of the 129 bins are needed: a direct DFT (16 k multiply-adds a frame)
            let mut row = [0.0f32; BINS];
            for (b, r) in row.iter_mut().enumerate() {
                let k = BIN0 + b;
                let (mut re, mut im) = (0.0f32, 0.0f32);
                for (n, v) in w.iter().enumerate() {
                    let m = (k * n) & (FFT - 1);
                    re += v * self.cos[m];
                    im -= v * self.sin[m];
                }
                *r = sqrtf(re * re + im * im);
            }
            self.next += 1;
            f(&row);
        }
        let drop = self.next * HOP as i64 - (FFT / 2) as i64 - self.off;
        if drop > 0 {
            self.buf.drain(..drop as usize);
            self.off += drop;
        }
    }
}
