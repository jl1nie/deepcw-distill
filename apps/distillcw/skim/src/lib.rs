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
    /// every open channel's characters of the last minute, with the stream time each was decoded
    /// at (`CharEvent`, `Channel::frame_time`)
    chars: std::collections::HashMap<(usize, u64), std::collections::VecDeque<(f64, String)>>,
}

/// The SNR of the station that sent `call` on this channel: as [`snr_db`], but over the steps
/// while the call was sent, from the characters' times, so that a caller on a runner's channel
/// gets his own and not the runner's. Of its last two copies the earlier is taken: a caller's
/// call is copied first from him and then from the runner answering (`JH1XYZ 5NN 10H`), a
/// runner's every copy is his own. The span runs from the output of the character before it
/// (a character is output at its end; a slow `J` lasts over a second) to its own last one.
/// `None` when the call is not among the characters kept.
pub fn call_snr_db(ch: &Channel, chars: &std::collections::VecDeque<(f64, String)>, call: &str, noise_var: Option<f64>) -> Option<f64> {
    let var = noise_var?;
    // the characters as one string (spaces dropped), each byte with its event's index
    let mut text = String::new();
    let mut idx = vec![];
    for (k, (_, c)) in chars.iter().enumerate().filter(|(_, (_, c))| c.trim() != "") {
        text += c;
        idx.extend(std::iter::repeat_n(k, c.len()));
    }
    let found: Vec<(usize, usize)> = text.match_indices(call).map(|(i, m)| (idx[i], idx[i + m.len() - 1])).collect();
    let &(first, last) = found.get(found.len().checked_sub(2).unwrap_or(0))?;
    let a = if first > 0 { chars[first - 1].0 } else { chars[first].0 - 1.0 };
    let b = chars[last].0;
    // a step counts when it lies within the span (it ends at its time and lasts 0.1 s)
    let peak = ch.pw_hist.iter().filter(|(t, _)| *t - 0.1 >= a - 0.05 && *t <= b + 0.05).map(|x| x.1).fold(0.0, f64::max) - var * ch.noise_gain();
    (peak > 0.0).then(|| 10.0 * (2.0 * peak / (var * 2500.0 / 1600.0)).log10())
}

/// A channel's SNR in 2500 Hz, dB, given the band's noise (`Skimmer::band_noise`): the
/// strongest station heard on it in the last 10 s (the fallback of [`call_snr_db`]).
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
    let peak = ch.pw_hist.iter().skip(n.saturating_sub(100)).map(|x| x.1).fold(0.0, f64::max) - var * ch.noise_gain();
    (peak > 0.0).then(|| 10.0 * (2.0 * peak / (var * 2500.0 / 1600.0)).log10())
}

/// The threads to run on: by default half the logical CPUs, and never all of them (a logger on
/// the same PC stalls when every core is busy): at most all but one.
pub fn threads(asked: Option<usize>) -> usize {
    let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
    let most = cpus.saturating_sub(1).max(1);
    asked.unwrap_or(cpus / 2).clamp(1, most)
}

impl Skimmer {
    /// IQ at `fs` S/s centred on `centre_hz`; channels opened in `lo_hz..hi_hz`; `threads` is
    /// held to [`threads`]' most.
    pub fn new(model: Arc<Model>, cfg: Config, fs: u32, centre_hz: f64, lo_hz: f64, hi_hz: f64, threads: usize) -> Result<Self, Error> {
        let mut wide = Wide::new(model, cfg, fs, centre_hz, lo_hz, hi_hz)?;
        // every character's time, for the SNR of the station that sent a call
        for s in wide.subs.iter_mut() {
            s.engine.record_events = true;
        }
        Ok(Self { wide, spotter: Spotter::new(), threads: crate::threads(Some(threads)), fs: fs as f64, since: 0, chars: Default::default() })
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
        let mut seen = std::collections::HashSet::new();
        self.spotter.begin();
        for i in 0..self.wide.subs.len() {
            let rf: Vec<f64> = self.wide.subs[i].engine.channels.iter().map(|ch| self.wide.rf(i, ch.f)).collect();
            let s = &mut self.wide.subs[i];
            for (ch, hz) in s.engine.channels.iter_mut().zip(rf) {
                let log = self.chars.entry((i, ch.id)).or_default();
                let ev = ch.dec.events.as_mut().map(std::mem::take).unwrap_or_default();
                for e in ev {
                    log.push_back((ch.frame_time(e.frame), e.ch));
                }
                while log.len() > 1 && log.back().unwrap().0 - log.front().unwrap().0 > 60.0 {
                    log.pop_front();
                }
                for mut sp in self.spotter.feed((i, ch.id), hz, None, &ch.lines) {
                    sp.snr_db = call_snr_db(ch, log, &sp.call, noise).or_else(|| snr_db(ch, noise));
                    out.push(sp);
                }
                seen.insert((i, ch.id));
            }
            // closed channels' text was read while they were open
            s.engine.closed.clear();
        }
        self.spotter.end();
        self.chars.retain(|k, _| seen.contains(k));
        out.sort_by(|a, b| a.t.total_cmp(&b.t));
        out
    }
}
