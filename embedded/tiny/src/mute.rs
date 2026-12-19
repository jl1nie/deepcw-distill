//! A receiver muted by our own transmission, given the band's noise back (the port of
//! `distillcw-core`'s `Engine::band_floor` / `fill_muted`, light on memory).
//!
//! While we send, the receiver's audio falls silent (the IC-705's network audio: digital zero),
//! or keeps only the audio stage's hiss. A decoder fed that silence and then the band again reads
//! the change as keying: a phantom character glued to the answer's first word. So, in the audio,
//! before anything else hears it: each 0.1 s step whose floor in the receiver's passband is
//! `DROP_DB` under the receive floor gets noise shaped as the band was heard (white noise through
//! a FIR made from the receive spectrum), and so does the start of the step after, up to where
//! the band is back. The decoder and the detector then hear on through our transmission what
//! they hear on receive. AGC FAST under a strong station pulled the IC-705's floor down by 32 dB
//! at most, never for long; the mute is far deeper.
//!
//! On the PC the receive spectrum is kept whole (100 steps); here each bin's lower quartile and
//! the receive floor's median are tracked (a step per update), a few kB in all.

use alloc::vec;
use alloc::vec::Vec;

use crate::FS;

/// Samples per step (0.1 s), as the front's.
pub const STEP: usize = 320;
const BINS: usize = STEP / 2 + 1;
/// The receiver's passband is looked for in this range (Hz).
const LO_HZ: f64 = 300.0;
const HI_HZ: f64 = 1500.0;
/// Our transmission: the passband's floor this far under the receive floor.
pub const DROP_DB: f32 = 40.0;
/// Tracker steps (dB per update): a bin's lower quartile, the receive floor's median.
const Q_STEP: f32 = 0.5;
/// Receive steps before the trackers are trusted (2 s).
const WARMUP: usize = 20;

pub struct Mute {
    /// off: the audio passes untouched (to compare)
    pub on: bool,
    cs: Vec<f32>,
    sn: Vec<f32>,
    win: Vec<f32>,
    /// each bin's lower quartile of |X|^2 (dB) over receive steps
    q25: Vec<f32>,
    /// the receive floor (dB), the median of the passband floor over receive steps
    rx: f32,
    rx_steps: usize,
    prev_low: bool,
    fill: Option<Fir>,
    rng: u64,
    /// steps given noise (diagnostics)
    pub filled: usize,
}

struct Fir {
    h: Vec<f32>,
    hist: Vec<f32>,
    pos: usize,
    rms: f32,
}

impl Fir {
    fn next(&mut self, white: f32) -> f32 {
        let n = self.h.len();
        self.hist[self.pos] = white;
        self.pos = (self.pos + 1) % n;
        // h reversed against the history, oldest first
        let mut acc = 0.0f32;
        for (k, &c) in self.h.iter().enumerate() {
            acc += c * self.hist[(self.pos + n - 1 - k) % n];
        }
        acc
    }
}

impl Default for Mute {
    fn default() -> Self {
        Self::new()
    }
}

impl Mute {
    pub fn new() -> Self {
        let tau = 2.0 * core::f64::consts::PI;
        let n = STEP;
        let mut cs = vec![0.0f32; n];
        let mut sn = vec![0.0f32; n];
        for (i, (c, s)) in cs.iter_mut().zip(sn.iter_mut()).enumerate() {
            *c = libm::cos(tau * i as f64 / n as f64) as f32;
            *s = libm::sin(tau * i as f64 / n as f64) as f32;
        }
        let win = (0..n).map(|i| (0.5 - 0.5 * libm::cos(tau * i as f64 / n as f64)) as f32).collect();
        Self { on: true, cs, sn, win, q25: vec![f32::NAN; BINS], rx: f32::NAN, rx_steps: 0, prev_low: false, fill: None, rng: 0x9e37_79b9_7f4a_7c15, filled: 0 }
    }

    /// One step of audio (STEP samples at FS); returns it with the band's noise added if the
    /// receiver was muted, else None.
    pub fn process(&mut self, x: &[f32]) -> Option<Vec<f32>> {
        if !self.on || x.len() != STEP {
            return None;
        }
        let p = self.power(x);
        let df = FS as f64 / STEP as f64;
        let range = (libm::ceil(LO_HZ / df) as usize)..=(libm::floor(HI_HZ / df) as usize);
        let ready = self.rx_steps >= WARMUP;
        // the passband: bins within 10 dB of the loudest (lower quartiles: noise, not stations)
        let floor = {
            let top = range.clone().map(|k| self.q25[k]).fold(f32::MIN, f32::max);
            let mut v: Vec<f32> = range.clone().filter(|&k| !ready || self.q25[k] >= top - 10.0).map(|k| p[k]).collect();
            v.sort_by(f32::total_cmp);
            v[v.len() / 5]
        };
        let low = ready && floor < self.rx - DROP_DB;
        if !low {
            self.learn(&p, floor);
        }
        let was = core::mem::replace(&mut self.prev_low, low);
        if !low && !was {
            self.fill = None;
            return None;
        }
        if self.fill.is_none() {
            if !ready {
                return None;
            }
            self.fill = Some(self.make_fir());
        }
        let mut y = x.to_vec();
        let n = if low {
            y.len()
        } else {
            // the receiver came back within this step: up to the first 10 ms block that is no
            // longer far under the band's noise
            let rms = self.fill.as_ref().map_or(0.0, |f| f.rms);
            let blk = FS / 100;
            y.chunks(blk).take_while(|b| libm::sqrtf(b.iter().map(|v| v * v).sum::<f32>() / b.len() as f32) < 0.1 * rms).count() * blk
        };
        let mut f = self.fill.take()?;
        for v in y.iter_mut().take(n) {
            let g = self.gauss();
            *v += f.next(g);
        }
        self.fill = Some(f);
        self.filled += 1;
        Some(y)
    }

    /// |X_k|^2 in dB of the Hann-windowed step, k = 0..=STEP/2 (a direct DFT: 0.1 s apart).
    fn power(&self, x: &[f32]) -> Vec<f32> {
        let n = STEP;
        let s: Vec<f32> = x.iter().zip(&self.win).map(|(a, w)| a * w).collect();
        (0..BINS)
            .map(|k| {
                let (mut a, mut b) = (0.0f32, 0.0f32);
                let mut idx = 0usize;
                for &v in &s {
                    a += v * self.cs[idx];
                    b += v * self.sn[idx];
                    idx = (idx + k) % n;
                }
                10.0 * libm::log10f(a * a + b * b + 1e-30)
            })
            .collect()
    }

    fn learn(&mut self, p: &[f32], floor: f32) {
        for (q, &v) in self.q25.iter_mut().zip(p) {
            if q.is_nan() {
                *q = v;
            } else {
                // a quantile tracker: up by 0.25 step above, down by 0.75 below
                *q += if v > *q { 0.25 * Q_STEP } else { -0.75 * Q_STEP };
            }
        }
        if self.rx.is_nan() {
            self.rx = floor;
        } else {
            self.rx += if floor > self.rx { 0.5 * Q_STEP } else { -0.5 * Q_STEP };
        }
        self.rx_steps += 1;
    }

    /// A zero-phase, Hann-tapered FIR whose response is the receive spectrum: white noise of unit
    /// variance through it has |X_k|^2 of mean 10^(q25_k/10) / -ln 0.75 (the quartile of an
    /// exponential), as the band had.
    fn make_fir(&self) -> Fir {
        let n = STEP;
        let w2: f32 = self.win.iter().map(|w| w * w).sum();
        let amp: Vec<f32> = self.q25.iter().map(|&q| libm::sqrtf(libm::powf(10.0, q / 10.0) / 0.287_682 / w2)).collect();
        // h[m] = (1/n) sum_k A_k e^{i 2 pi k m / n}, A real and even: a cosine sum
        let mut h = vec![0.0f32; n];
        for (m, hm) in h.iter_mut().enumerate() {
            let d = (m + n - n / 2) % n; // centred
            let mut acc = amp[0];
            let mut idx = 0usize;
            for (k, &a) in amp.iter().enumerate().skip(1) {
                idx = (idx + d) % n;
                acc += if k == n / 2 { a * self.cs[idx] } else { 2.0 * a * self.cs[idx] };
            }
            *hm = acc / n as f32 * self.win[m];
        }
        let rms = libm::sqrtf(h.iter().map(|v| v * v).sum());
        Fir { hist: vec![0.0; n], pos: 0, h, rms }
    }

    /// A standard normal deviate (Box-Muller on a fixed LCG: the same audio, the same text).
    fn gauss(&mut self) -> f32 {
        let mut u = || {
            self.rng = self.rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (a, b) = (u(), u());
        (libm::sqrt(-2.0 * libm::log(a)) * libm::cos(2.0 * core::f64::consts::PI * b)) as f32
    }
}
