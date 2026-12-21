//! DistillCW's contest skimmer: a whole band of IQ (a SpyServer, or a recording) through the
//! wideband receiver (`distillcw_core::wide`: one skimmer `Engine` per 594 Hz sub-band), the
//! copied text read for callsigns ([`spot`]), and the spots served to loggers in the DX cluster's
//! format over telnet ([`cluster`]).

pub mod cluster;
pub mod fake;
pub mod scene;
pub mod spot;
pub mod spyserver;

use distillcw_core::decoder::{Error, Model};
use distillcw_core::engine::{Channel, Config};
use distillcw_core::wide::Wide;
use num_complex::Complex32;
use std::sync::Arc;

pub use spot::{Kind, Spot, Spotter};

/// The wideband receiver and the spotter on its channels.
pub struct Skimmer {
    pub wide: Wide,
    pub spotter: Spotter,
    threads: usize,
    fs: f64,
    /// IQ samples since the channels were last read
    since: usize,
}

/// A channel's SNR in 2500 Hz, dB, given the band's noise (`Skimmer::band_noise`).
///
/// The channel filter's mean |y|² every 0.1 s step (`Channel::pw_hist`): a carrier of amplitude
/// A held down a whole step gives (A/2)² wherever it is in the filter, noise of variance σ²
/// gives σ² Σh². The strongest step of the last 10 s is taken for key down (a dah outlasts a
/// step up to 36 wpm), less the noise's share; the carrier's power A²/2 over σ² · 2500 / 1600
/// (the noise in 2500 Hz of the band's 1600) is the SNR. Not the station's own floor (its lower
/// steps: a strong station's transitions stay in them, and spots read 4 dB under, weak ones
/// 24 dB over), nor the steps' coherent mean (5 Hz off the carrier cost 4 dB).
pub fn snr_db(ch: &Channel, noise_var: Option<f64>) -> Option<f64> {
    let var = noise_var?;
    let n = ch.pw_hist.len();
    if n < 10 {
        return None;
    }
    let peak = ch.pw_hist.iter().skip(n.saturating_sub(100)).copied().fold(0.0, f64::max) - var * ch.noise_gain();
    (peak > 0.0).then(|| 10.0 * (2.0 * peak / (var * 2500.0 / 1600.0)).log10())
}

impl Skimmer {
    /// IQ at `fs` S/s centred on `centre_hz`; channels opened in `lo_hz..hi_hz`.
    pub fn new(model: Arc<Model>, cfg: Config, fs: u32, centre_hz: f64, lo_hz: f64, hi_hz: f64, threads: usize) -> Result<Self, Error> {
        Ok(Self { wide: Wide::new(model, cfg, fs, centre_hz, lo_hz, hi_hz)?, spotter: Spotter::new(), threads, fs: fs as f64, since: 0 })
    }

    /// Push IQ; the spots found in what was copied since the last read (every 0.25 s of IQ).
    pub fn push(&mut self, iq: &[Complex32]) -> Result<Vec<Spot>, Error> {
        self.wide.push(iq, self.threads)?;
        self.since += iq.len();
        if (self.since as f64) < self.fs * 0.25 {
            return Ok(vec![]);
        }
        self.since = 0;
        Ok(self.read())
    }

    /// The end of a recording: run what is left, and the spots in it.
    pub fn flush(&mut self) -> Result<Vec<Spot>, Error> {
        self.wide.flush(self.threads)?;
        Ok(self.read())
    }

    /// The band's noise (`Engine::noise_var`): the lower fifth of the sub-bands'. An SDR's noise
    /// is flat across the band, while a sub-band's own floor (the median of its 10 Hz bins) rises
    /// under a strong station's keying sidelobes: in the synthetic ALL JA band, stations over
    /// +30 dB read 8.5 dB under their SNR with it, within 1.4 dB on a sparse band.
    pub fn band_noise(&self) -> Option<f64> {
        let mut v: Vec<f64> = self.wide.subs.iter().filter_map(|s| s.engine.noise_var).collect();
        if v.is_empty() {
            return None;
        }
        v.sort_by(f64::total_cmp);
        Some(v[v.len() / 5])
    }

    /// Open channels.
    pub fn channels(&self) -> usize {
        self.wide.subs.iter().map(|s| s.engine.channels.len()).sum()
    }

    fn read(&mut self) -> Vec<Spot> {
        let mut out = vec![];
        let noise = self.band_noise();
        self.spotter.begin();
        for i in 0..self.wide.subs.len() {
            let rf: Vec<f64> = self.wide.subs[i].engine.channels.iter().map(|ch| self.wide.rf(i, ch.f)).collect();
            let s = &mut self.wide.subs[i];
            for (ch, hz) in s.engine.channels.iter().zip(rf) {
                out.extend(self.spotter.feed((i, ch.id), hz, snr_db(ch, noise), &ch.lines));
            }
            // closed channels' text was read while they were open
            s.engine.closed.clear();
        }
        self.spotter.end();
        out.sort_by(|a, b| a.t.total_cmp(&b.t));
        out
    }
}
