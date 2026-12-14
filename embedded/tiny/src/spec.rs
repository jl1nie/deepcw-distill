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
    /// the first bin given (`BIN0` for the model; a display may look elsewhere)
    bin0: usize,
    buf: Vec<f32>,
    /// stream index of buf[0]
    off: i64,
    next: i64,
    window: Vec<f32>,
    /// e^{-2πi m/256} for m < 128
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
    /// bit reversal of 0..256
    rev: Vec<u8>,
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
            bin0: BIN0,
            buf: vec![0.0; FFT / 2],
            off: -(FFT as i64) / 2,
            next: 0,
            window: (0..FFT).map(|n| (0.5 - 0.5 * cos(tau * n as f64 / FFT as f64)) as f32).collect(),
            tw_re: (0..FFT / 2).map(|m| cos(tau * m as f64 / FFT as f64) as f32).collect(),
            tw_im: (0..FFT / 2).map(|m| -sin(tau * m as f64 / FFT as f64) as f32).collect(),
            rev: (0..FFT).map(|i| (i as u8).reverse_bits()).collect(),
        }
    }

    /// Frames of bins `bin0..bin0 + BINS` (12.5 Hz each) instead of the model's 400-1200 Hz:
    /// for a display centred elsewhere.
    pub fn with_bin0(bin0: usize) -> Self {
        Self { bin0: bin0.min(FFT / 2 - BINS), ..Self::new() }
    }

    /// Append audio; `f` gets each new frame (65 magnitudes) in order.
    pub fn push(&mut self, x: &[f32], f: impl FnMut(&[f32; BINS])) {
        self.push_every(x, 1, f);
    }

    /// As [`Frames::push`], but only frames whose index is a multiple of `every` are made and
    /// given to `f` (the others are skipped, not computed): for a display that shows one
    /// frame in `every`.
    pub fn push_every(&mut self, x: &[f32], every: usize, mut f: impl FnMut(&[f32; BINS])) {
        let every = every.max(1) as i64;
        self.buf.extend_from_slice(x);
        let mut re = [0.0f32; FFT];
        let mut im = [0.0f32; FFT];
        let t0 = crate::prof::now();
        while self.next * HOP as i64 + (FFT / 2) as i64 <= self.off + self.buf.len() as i64 {
            if self.next % every != 0 {
                self.next += 1;
                continue;
            }
            let st = (self.next * HOP as i64 - (FFT / 2) as i64 - self.off) as usize;
            // radix-2 FFT of the windowed frame, input in bit-reversed order
            for k in 0..FFT {
                let j = self.rev[k] as usize;
                re[j] = self.buf[st + k] * self.window[k];
                im[j] = 0.0;
            }
            let mut len = 2;
            while len <= FFT {
                let half = len / 2;
                let step = FFT / len;
                for s in (0..FFT).step_by(len) {
                    for j in 0..half {
                        let (wr, wi) = (self.tw_re[j * step], self.tw_im[j * step]);
                        let (a, b) = (s + j, s + j + half);
                        let tr = re[b] * wr - im[b] * wi;
                        let ti = re[b] * wi + im[b] * wr;
                        re[b] = re[a] - tr;
                        im[b] = im[a] - ti;
                        re[a] += tr;
                        im[a] += ti;
                    }
                }
                len *= 2;
            }
            let mut row = [0.0f32; BINS];
            for (b, r) in row.iter_mut().enumerate() {
                let k = self.bin0 + b;
                *r = sqrtf(re[k] * re[k] + im[k] * im[k]);
            }
            self.next += 1;
            f(&row);
        }
        crate::prof::add(crate::prof::Part::Spec, t0);
        let drop = self.next * HOP as i64 - (FFT / 2) as i64 - self.off;
        if drop > 0 {
            self.buf.drain(..drop as usize);
            self.off += drop;
        }
    }
}
