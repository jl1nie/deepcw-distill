//! What the monitor plays in the demo: the band at a listening level, held under a ceiling by an
//! AGC as a receiver's, and our sidetone.
//!
//! The band's noise has unit power; a listening level puts it at `band` (0.04 in the desktop app,
//! 0.16 on the web for a phone's speaker). The demo's strongest stations are 45 dB and more over
//! the noise in the band (+29 dBFS at the web's level, 16% of a pileup's samples over full
//! scale), so a level that lets the noise be heard clipped them: in the web version a
//! DynamicsCompressor after it let each onset through (and added its make-up gain). The AGC looks
//! 5 ms ahead (the audio is that much late) and holds the largest sample coming, so the gain is
//! down before a strong station's first sample, and lets it back with a 0.3 s time constant, as
//! a rig's AGC FAST: a strong station comes out at `CEILING`, the noise between his elements
//! comes back after him.

use std::collections::VecDeque;

use crate::FS;

/// The band's peaks are held here (full scale 1.0); the sidetone is added on top of the band,
/// which is muted while we send.
pub const CEILING: f32 = 0.8;
const LOOK_S: f64 = 0.005;
const RELEASE_S: f64 = 0.3;

pub struct Monitor {
    band: f32,
    side: f32,
    /// band (scaled) and sidetone, `look` samples behind the input
    delay: VecDeque<(f32, f32)>,
    look: usize,
    /// the held peak
    env: f32,
    rel: f32,
}

impl Monitor {
    /// `band`: the noise's level; `side`: the sidetone's.
    pub fn new(band: f32, side: f32) -> Self {
        let look = (LOOK_S * FS as f64).round() as usize;
        Self {
            band,
            side,
            delay: VecDeque::with_capacity(look + 1),
            look,
            env: 0.0,
            rel: (-1.0 / (RELEASE_S * FS as f64)).exp() as f32,
        }
    }

    /// Band and sidetone blocks of the same length (3200 Hz) to what is played.
    pub fn mix(&mut self, x: &[f32], side: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(x.len());
        for (&a, &s) in x.iter().zip(side) {
            self.delay.push_back((self.band * a, self.side * s));
            // the largest sample from the one played now to the newest: a short window, so
            // looked at whole
            let peak = self.delay.iter().fold(0f32, |p, d| p.max(d.0.abs()));
            self.env = peak.max(self.env * self.rel);
            if self.delay.len() > self.look {
                let (b, s) = self.delay.pop_front().unwrap();
                let g = if self.env > CEILING { CEILING / self.env } else { 1.0 };
                out.push((b * g + s).clamp(-1.0, 1.0));
            } else {
                out.push(0.0);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strong_station_held_under_the_ceiling_and_noise_left_alone() {
        let mut m = Monitor::new(0.16, 0.15);
        let fs = FS as f64;
        // 1 s of noise-like signal at unit power, then a +45 dB carrier keyed on for 0.2 s
        let mut r = 1u64;
        let mut noise = || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            ((r % 2000) as f32 / 1000.0 - 1.0) * 1.7
        };
        let mut x: Vec<f32> = (0..FS).map(|_| noise()).collect();
        let n0 = x.len();
        x.extend((0..(0.2 * fs) as usize).map(|i| 250.0 * (2.0 * std::f64::consts::PI * 700.0 * i as f64 / fs).sin() as f32));
        x.extend((0..2 * FS).map(|_| noise()));
        let y = m.mix(&x, &vec![0.0; x.len()]);
        let peak = y.iter().fold(0f32, |p, v| p.max(v.abs()));
        assert!(peak <= CEILING + 1e-4, "peak {peak}");
        // the noise before the station passes at its level (0.16 · 1.7 at most)
        let before = y[100..n0].iter().fold(0f32, |p, v| p.max(v.abs()));
        assert!((before - 0.16 * 1.7).abs() < 0.01, "noise {before}");
        // and is back within 1.5 s after it
        let end = y.len() - FS / 2;
        let after = y[end..].iter().fold(0f32, |p, v| p.max(v.abs()));
        assert!(after > 0.2, "noise after {after}");
    }
}
