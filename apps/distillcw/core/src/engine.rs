//! The skimmer (port of `deepcw_gui/engine.py`).
//!
//! Audio arrives at 3200 Hz in blocks of any size and is processed in 0.1 s steps. The engine
//! keeps the last 30 s, looks for keyed signals in `lo..hi` every 0.5 s (Welch spectrum, 10 Hz
//! bins, peaks >= `thresh_db` over the median, skirts of a 15 dB stronger peak within 60 Hz
//! ignored, a new peak must show up twice), pulls a channel filter onto each one, keeps it
//! tuned (AFC) and runs one streaming decoder per channel. Channels not seen for
//! `close_after` s close.
//!
//! Single mode decodes one station. On its own it listens to the whole band, locks onto the
//! first signal that appears (the strongest, if several appear in the same look), follows it
//! with AFC and lets go after `single_release` s without it; then it waits for the next one.
//! A channel placed by the user (`set_single(f)`) is pinned instead: it stays put until replaced.

use std::sync::Arc;

use rustfft::{num_complex::Complex, Fft, FftPlanner};
use serde::Serialize;

use crate::decoder::{Error, Model, StreamingDecoder, BINS};

/// `single_switch`: a carrier this far over the channel's floor counts as a station.
const SWITCH_SNR_DB: f64 = 6.0;
/// Our own transmission, seen in the receiver's audio (muted, or our sidetone alone): the
/// band's floor this far under the receive floor ...
const TX_DROP_DB: f64 = 20.0;
/// ... at every 0.1 s step for this long.
const TX_MIN_S: f64 = 0.5;
/// After our transmission, whom to take is decided once the detector's 1.5 s look holds only
/// what came on after it; nobody by this long after it: keep the station.
const TX_REARM_S: (f64, f64) = (1.5, 5.0);
/// Once we have sent to the station, the end of its over waits this long (s) for our answer
/// before Single moves on (instead of `single_switch`).
const TX_ENGAGED_GAP_S: f64 = 3.0;
/// We answer the station whose over just ended: a move to another this shortly (s) before our
/// transmission began is undone.
const TX_UNDO_S: f64 = 3.0;

/// Our own transmissions, from the band's floor (single mode, listening only).
#[derive(Default)]
struct Tx {
    /// band floor (dB) of each receive step in the last 10 s
    rx_floor: std::collections::VecDeque<(f64, f64)>,
    /// start of the current run of steps far under the receive floor
    low_since: Option<f64>,
    /// sending now
    on: bool,
    /// the end of our last transmission, while whom to take after it is still to be decided
    rearm: Option<f64>,
    /// we have sent to the station locked now
    engaged: bool,
    /// the last move at the end of an over: (the station left, when)
    moved: Option<(f64, f64)>,
}
use crate::steer::Steer;
use crate::FS;

pub const OUT_PITCH: f64 = 800.0; // every channel is pulled to DeepCW's 800 Hz
pub const WF_FFT: usize = 640; // waterfall: 5 Hz bins
pub const WF_HOP: usize = 320; // one row per 0.1 s
const LINE_GAP: f64 = 3.0; // s without a character: the next one starts a new line

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Skimmer,
    Single,
}

#[derive(Debug, Clone, Serialize)]
pub struct Line {
    /// stream time of the first character, s
    pub t: f64,
    pub text: String,
    /// the decoder's confidence in each character of `text`, percent
    pub conf: Vec<u8>,
}

pub struct Channel {
    pub id: u64,
    pub f: f64,
    pub pinned: bool,
    st: Steer,
    pub dec: StreamingDecoder,
    pub opened: f64,
    pub seen: f64,
    pub lines: Vec<Line>,
    last_char: f64,
    pub level_db: f64,
    nb: std::collections::VecDeque<f64>,
    /// stream time of the decoder's first sample (it starts with the catch-up audio)
    pub t0: f64,
    /// (stream time, carrier power) every step, last 30 s
    pub nb_hist: std::collections::VecDeque<(f64, f64)>,
}

impl Channel {
    /// Stream time of a decoder output frame.
    pub fn frame_time(&self, frame: i64) -> f64 {
        self.t0 + frame as f64 * 0.03 - self.st.delay
    }

    /// The carrier has stayed off from `t_from` to the latest step, for at least `need` s:
    /// every 0.1 s step wholly after `t_from` below the midpoint (in dB) between the noise
    /// floor and the peak just before. False when the signal is not clearly above the floor
    /// (another station on the channel, or too weak to tell).
    pub fn quiet_since(&self, t_from: f64, need: f64, min_snr_db: f64, frac: f64) -> bool {
        let Some(&(t_last, _)) = self.nb_hist.back() else { return false };
        if t_last - t_from < need {
            return false;
        }
        let db = |p: f64| 10.0 * (p + 1e-12).log10();
        let mut recent: Vec<f64> = self.nb_hist.iter().filter(|(t, _)| *t >= t_last - 10.0).map(|x| x.1).collect();
        recent.sort_by(f64::total_cmp);
        let floor = db(recent[recent.len() / 5]);
        let peak = db(self.nb_hist.iter().filter(|(t, _)| *t >= t_from - 1.0 && *t <= t_from + 0.1).map(|x| x.1).fold(0.0, f64::max));
        if peak - floor < min_snr_db {
            return false;
        }
        let thr = floor + frac * (peak - floor);
        self.nb_hist.iter().filter(|(t, _)| t - 0.1 >= t_from).all(|x| db(x.1) < thr)
    }

    /// A carrier at least `db_over` dB over the noise floor came on after `t_from`.
    pub fn on_after(&self, t_from: f64, db_over: f64) -> bool {
        let Some(&(t_last, _)) = self.nb_hist.back() else { return false };
        let db = |p: f64| 10.0 * (p + 1e-12).log10();
        let mut recent: Vec<f64> = self.nb_hist.iter().filter(|(t, _)| *t >= t_last - 10.0).map(|x| x.1).collect();
        recent.sort_by(f64::total_cmp);
        let floor = db(recent[recent.len() / 5]);
        self.nb_hist.iter().filter(|(t, _)| t - 0.1 >= t_from).any(|x| db(x.1) >= floor + db_over)
    }

    /// How long (s) the carrier has been off: since the last 0.1 s step above the midpoint (in
    /// dB) between the noise floor and the peak of the last 10 s. None when the channel holds
    /// nothing `min_snr_db` over the floor.
    pub fn off_for(&self, min_snr_db: f64) -> Option<f64> {
        let &(t_last, _) = self.nb_hist.back()?;
        let db = |p: f64| 10.0 * (p + 1e-12).log10();
        let mut recent: Vec<f64> = self.nb_hist.iter().filter(|(t, _)| *t >= t_last - 10.0).map(|x| x.1).collect();
        recent.sort_by(f64::total_cmp);
        let floor = db(recent[recent.len() / 5]);
        let peak = db(recent[recent.len() - 1]);
        if peak - floor < min_snr_db {
            return None;
        }
        let thr = floor + 0.5 * (peak - floor);
        let on = self.nb_hist.iter().rev().find(|x| db(x.1) >= thr)?.0;
        Some(t_last - on)
    }

    /// Strongest carrier level between t0 and t1, dB.
    pub fn level_between(&self, t0: f64, t1: f64) -> f64 {
        let m = self.nb_hist.iter().filter(|(t, _)| *t >= t0 - 0.1 && *t <= t1 + 0.1).map(|x| x.1).fold(0.0, f64::max);
        10.0 * (m + 1e-12).log10()
    }
}

impl Channel {
    /// Lines with whitespace collapsed.
    pub fn text_lines(&self) -> Vec<String> {
        self.lines.iter().map(|l| l.text.split_whitespace().collect::<Vec<_>>().join(" ")).collect()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Closed {
    pub t: f64,
    pub f: f64,
    pub text: String,
}

pub struct Config {
    pub bw: f64,
    pub lo: f64,
    pub hi: f64,
    pub thresh_db: f64,
    pub max_channels: usize,
    pub close_after: f64,
    /// single mode: let go of a station not heard for this long, s
    pub single_release: f64,
    /// single mode, listening only: once the station's carrier has been off this long (s; the
    /// end of its over), move to whoever is sending elsewhere (the strongest), so the decoder
    /// follows a QSO or a pileup from over to over. None: keep the station until
    /// `single_release` (the demo's operator, which holds the station it works).
    pub single_switch: Option<f64>,
    /// the idle reset (s with no character), used only if the model needs it
    /// (`Meta::needs_idle_reset`)
    pub reset_after: Option<f64>,
    pub afc: f64,
    pub spec_seconds: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            bw: 50.0,
            lo: 300.0,
            hi: 1500.0,
            thresh_db: 6.0,
            max_channels: 12,
            close_after: 20.0,
            single_release: 5.0,
            single_switch: None,
            reset_after: Some(4.0),
            afc: 0.3,
            spec_seconds: 6.0,
        }
    }
}

pub struct Engine {
    model: Arc<Model>,
    pub cfg: Config,
    pub mode: Mode,
    buf: Vec<f32>,
    n: usize,
    pub channels: Vec<Channel>,
    pub closed: Vec<Closed>,
    /// waterfall rows (dB, WF_FFT/2+1 bins of 5 Hz) not yet taken by the display
    pub wf_rows: Vec<Vec<f32>>,
    wf_pending: usize,
    wf_fft: Arc<dyn Fft<f32>>,
    wf_win: Vec<f32>,
    det_fft: Arc<dyn Fft<f64>>,
    next_det: f64,
    prev_peaks: Vec<f64>,
    next_id: u64,
    cur: usize, // samples of the block being processed (not yet fed to the channels)
    /// single mode: frequencies not to lock onto again before a time (worked, unreadable)
    single_avoid: Vec<(f64, f64)>,
    /// single mode: no new lock before this time
    single_wait: f64,
    /// channels opened from now on record character events (for the demo operator)
    pub record_events: bool,
    pub cpu_s: f64,
    tx: Tx,
}

impl Engine {
    pub fn new(model: Arc<Model>, cfg: Config) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let wf_win = hanning(WF_FFT).into_iter().map(|v| v as f32).collect();
        Self {
            model,
            cfg,
            mode: Mode::Skimmer,
            buf: vec![0.0; 30 * FS],
            n: 0,
            channels: vec![],
            closed: vec![],
            wf_rows: vec![],
            wf_pending: 0,
            wf_fft: planner.plan_fft_forward(WF_FFT),
            wf_win,
            det_fft: FftPlanner::<f64>::new().plan_fft_forward(320),
            next_det: 0.5,
            prev_peaks: vec![],
            next_id: 1,
            cur: 0,
            single_avoid: vec![],
            single_wait: 0.0,
            record_events: false,
            cpu_s: 0.0,
            tx: Tx::default(),
        }
    }

    /// Stream time, s.
    pub fn t(&self) -> f64 {
        self.n as f64 / FS as f64
    }

    pub fn spec_frames(&self) -> usize {
        (self.cfg.spec_seconds * FS as f64 / 48.0) as usize
    }

    fn recent(&self, n: usize) -> Vec<f32> {
        let l = self.buf.len();
        let n = n.min(self.n).min(l);
        let i = self.n % l;
        if n > i {
            let mut v = self.buf[l - (n - i)..].to_vec();
            v.extend_from_slice(&self.buf[..i]);
            v
        } else {
            self.buf[i - n..i].to_vec()
        }
    }

    /// Feed audio at 3200 Hz.
    /// The CPU time is added to `cpu_s`, except on WASM (no clock there: the caller adds it).
    pub fn push(&mut self, x: &[f32]) -> Result<(), Error> {
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = std::time::Instant::now();
        for b in x.chunks(320) {
            self.step(b)?;
        }
        self.trim_spec();
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.cpu_s += t0.elapsed().as_secs_f64();
        }
        Ok(())
    }

    fn step(&mut self, x: &[f32]) -> Result<(), Error> {
        let l = self.buf.len();
        let i = self.n % l;
        if x.len() <= l - i {
            self.buf[i..i + x.len()].copy_from_slice(x);
        } else {
            self.buf[i..].copy_from_slice(&x[..l - i]);
            self.buf[..x.len() - (l - i)].copy_from_slice(&x[l - i..]);
        }
        self.n += x.len();
        self.cur = x.len();
        self.waterfall(x.len());
        if self.cfg.single_switch.is_some() {
            self.watch_tx(x)?;
        }
        if self.t() >= self.next_det {
            self.next_det = self.t() + 0.5;
            match self.mode {
                Mode::Skimmer => self.track()?,
                Mode::Single => self.track_single()?,
            }
        }
        let t = self.t();
        for ch in self.channels.iter_mut() {
            feed(ch, x, t)?;
            if self.tx.on {
                // our own transmission is no level of the station's
                ch.nb_hist.pop_back();
            }
        }
        self.cur = 0;
        {
            let after = if self.mode == Mode::Skimmer { self.cfg.close_after } else { self.cfg.single_release };
            let stale: Vec<u64> = self
                .channels
                .iter()
                .filter(|c| !c.pinned && !self.tx.on && t - c.seen > after)
                .map(|c| c.id)
                .collect();
            for id in stale {
                self.close(id);
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ waterfall
    fn waterfall(&mut self, n_new: usize) {
        self.wf_pending += n_new;
        while self.wf_pending >= WF_HOP {
            self.wf_pending -= WF_HOP;
            let seg = self.recent(WF_FFT + self.wf_pending);
            if seg.len() < WF_FFT {
                continue;
            }
            let mut z: Vec<Complex<f32>> =
                seg[..WF_FFT].iter().zip(&self.wf_win).map(|(a, w)| Complex::new(a * w, 0.0)).collect();
            self.wf_fft.process(&mut z);
            self.wf_rows.push(z[..WF_FFT / 2 + 1].iter().map(|c| 10.0 * (c.norm_sqr() + 1e-12).log10()).collect());
        }
    }

    /// Centre frequency of each waterfall bin, Hz.
    pub fn wf_freqs() -> Vec<f64> {
        (0..=WF_FFT / 2).map(|k| k as f64 * FS as f64 / WF_FFT as f64).collect()
    }

    // ------------------------------------------------------------ detection
    /// Signals in the band now: (frequency, power).
    fn detect(&mut self) -> Vec<(f64, f64)> {
        let x = self.recent((1.5 * FS as f64) as usize);
        let seg = 320;
        let m = x.len() / seg;
        if m < 2 {
            return vec![];
        }
        let win = hanning(seg);
        let nb = seg / 2 + 1;
        let mut p = vec![0.0f64; nb];
        let mut z = vec![Complex::new(0.0f64, 0.0); seg];
        for r in 0..m {
            for k in 0..seg {
                z[k] = Complex::new(x[r * seg + k] as f64 * win[k], 0.0);
            }
            self.det_fft.process(&mut z);
            for k in 0..nb {
                p[k] += z[k].norm_sqr();
            }
        }
        p.iter_mut().for_each(|v| *v /= m as f64);
        let df = FS as f64 / seg as f64;
        let band: Vec<usize> = (0..nb).filter(|&k| k as f64 * df >= self.cfg.lo && k as f64 * df <= self.cfg.hi).collect();
        let floor = median(band.iter().map(|&k| p[k]).collect()) + 1e-20;
        let mut peaks = vec![];
        for &k in &band {
            if k == 0 || k + 1 >= nb {
                continue;
            }
            if p[k] >= p[k - 1] && p[k] > p[k + 1] && 10.0 * (p[k] / floor).log10() >= self.cfg.thresh_db {
                let (a, b, c) = ((p[k - 1] + 1e-20).ln(), (p[k] + 1e-20).ln(), (p[k + 1] + 1e-20).ln());
                let den = a - 2.0 * b + c;
                let off = if den != 0.0 { 0.5 * (a - c) / den } else { 0.0 };
                peaks.push((k as f64 * df + off * df, p[k]));
            }
        }
        let strong = 10f64.powf(1.5);
        let peaks: Vec<(f64, f64)> = peaks
            .iter()
            .copied()
            .filter(|&(fk, pk)| !peaks.iter().any(|&(fj, pj)| (fj - fk).abs() <= 60.0 && pj > pk * strong))
            .collect();
        let prev = std::mem::replace(&mut self.prev_peaks, peaks.iter().map(|p| p.0).collect());
        peaks
            .into_iter()
            .filter(|&(fk, _)| {
                self.channels.iter().any(|c| (fk - c.f).abs() <= 20.0) || prev.iter().any(|g| (fk - g).abs() <= 15.0)
            })
            .collect()
    }

    fn track(&mut self) -> Result<(), Error> {
        let t = self.t();
        for (f, _) in self.detect() {
            let near = (0..self.channels.len())
                .min_by(|&a, &b| (self.channels[a].f - f).abs().partial_cmp(&(self.channels[b].f - f).abs()).unwrap());
            match near {
                Some(i) if (self.channels[i].f - f).abs() <= 20.0 => {
                    let afc = self.cfg.afc;
                    let ch = &mut self.channels[i];
                    ch.seen = t;
                    if !ch.pinned {
                        ch.f += afc * (f - ch.f); // AFC: follow drift / refine
                        ch.st.f = ch.f;
                    }
                }
                _ if self.channels.len() < self.cfg.max_channels => {
                    self.open(f, false)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Our own transmission, from the band's floor (the median of 10 Hz bins over lo..hi in each
    /// 0.1 s step): while we send, the receiver is muted or plays our sidetone alone, so the
    /// floor falls far under the receive floor and stays there, also between the elements (a
    /// strong station pulling the AGC down lets it rise in every gap). When it ends, the
    /// decoders start afresh.
    fn watch_tx(&mut self, x: &[f32]) -> Result<(), Error> {
        let seg = 320;
        if x.len() < seg {
            return Ok(());
        }
        let t = self.t();
        let win = hanning(seg);
        let mut z: Vec<Complex<f64>> = x[x.len() - seg..].iter().zip(&win).map(|(&a, w)| Complex::new(a as f64 * w, 0.0)).collect();
        self.det_fft.process(&mut z);
        let df = FS as f64 / seg as f64;
        let band: Vec<f64> = (1..seg / 2)
            .filter(|&k| k as f64 * df >= self.cfg.lo && k as f64 * df <= self.cfg.hi)
            .map(|k| z[k].norm_sqr())
            .collect();
        if band.is_empty() {
            return Ok(());
        }
        let floor = 10.0 * (median(band) + 1e-30).log10();
        let tx = &mut self.tx;
        tx.rx_floor.retain(|&(t0, _)| t0 >= t - 10.0);
        let rx = (tx.rx_floor.len() >= 10).then(|| median(tx.rx_floor.iter().map(|x| x.1).collect()));
        let low = rx.is_some_and(|r| floor < r - TX_DROP_DB);
        if low {
            let since = *tx.low_since.get_or_insert(t);
            if !tx.on && t - since >= TX_MIN_S {
                tx.on = true;
                tx.rearm = None;
                tx.engaged = true;
                // we answer the station whose over just ended, not one taken since
                let undo = tx.moved.take().filter(|&(_, at)| since - at <= TX_UNDO_S).map(|m| m.0);
                if let (Some(f), Some(ch)) = (undo, self.channels.first())
                    && !ch.pinned
                {
                    let id = ch.id;
                    self.close(id);
                    self.open(f, false)?;
                    self.tx.engaged = true;
                }
            }
        } else {
            tx.low_since = None;
            tx.rx_floor.push_back((t, floor));
            if tx.on {
                tx.on = false;
                tx.rearm = Some(t);
            }
        }
        Ok(())
    }

    /// Our own transmission is going on (seen in the audio; single mode, listening only).
    pub fn sending(&self) -> bool {
        self.tx.on
    }

    /// Single mode: follow the station we have, or lock onto the first one to appear (and, with
    /// `single_switch`, move on to the next station to send once its over ends).
    fn track_single(&mut self) -> Result<(), Error> {
        let t = self.t();
        let peaks = self.detect();
        if self.tx.on {
            // our own transmission: keep the station (it is listening to us); the sidetone is
            // no one to lock onto
            self.single_hold();
            return Ok(());
        }
        if let Some(end) = self.tx.rearm
            && t - end >= TX_REARM_S.0
        {
            // after our transmission: the station answers (keep it), else whoever calls now
            let cur = self.channels.first().map(|c| (c.id, c.f, c.pinned));
            let near = |f: f64| cur.is_some_and(|c| (f - c.1).abs() <= 20.0);
            if cur.is_some_and(|c| c.2) || peaks.iter().any(|p| near(p.0)) {
                self.tx.rearm = None;
            } else if let Some(&(f, _)) = peaks.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                if let Some((id, _, _)) = cur {
                    self.close(id);
                }
                self.open(f, false)?;
                self.tx.rearm = None;
                self.tx.engaged = true; // it answered us
                return Ok(());
            } else if t - end >= TX_REARM_S.1 {
                self.tx.rearm = None;
            }
        }
        let gap = self.cfg.single_switch.map(|g| if self.tx.engaged { TX_ENGAGED_GAP_S } else { g });
        if let Some(ch) = self.channels.first_mut() {
            let near = peaks.iter().map(|p| p.0).min_by(|a, b| (a - ch.f).abs().total_cmp(&(b - ch.f).abs()));
            if let Some(f) = near.filter(|f| (f - ch.f).abs() <= 20.0) {
                ch.seen = t;
                if !ch.pinned {
                    ch.f += self.cfg.afc * (f - ch.f);
                    ch.st.f = ch.f;
                }
            }
            // its over has ended and someone else is sending: follow them
            let over = !ch.pinned && self.tx.rearm.is_none() && gap.is_some_and(|gap| ch.off_for(SWITCH_SNR_DB).is_some_and(|q| q >= gap));
            if over {
                let (id, cf) = (ch.id, ch.f);
                if let Some(&(f, _)) = peaks.iter().filter(|p| (p.0 - cf).abs() > 30.0).max_by(|a, b| a.1.total_cmp(&b.1)) {
                    self.close(id);
                    self.open(f, false)?;
                    self.tx.engaged = false;
                    self.tx.moved = Some((cf, t));
                }
            }
            return Ok(());
        }
        if t < self.single_wait {
            return Ok(());
        }
        self.single_avoid.retain(|a| a.1 > t);
        let ok = |f: f64| !self.single_avoid.iter().any(|a| (a.0 - f).abs() <= 30.0);
        if let Some(&(f, _)) = peaks.iter().filter(|p| ok(p.0)).max_by(|a, b| a.1.total_cmp(&b.1)) {
            self.open(f, false)?;
            self.tx.engaged = false;
        }
        Ok(())
    }

    /// Single mode: keep the station we have even while it is silent (it is listening to us).
    pub fn single_hold(&mut self) {
        let t = self.t();
        for ch in self.channels.iter_mut() {
            ch.seen = t;
        }
    }

    /// Single mode: let go of the station we have and do not lock onto its frequency again for
    /// `avoid_s` (worked it, or cannot read it); lock onto the next one instead, but not before
    /// `wait_s` (1.5 s: the detector's look then holds only what came on after now).
    pub fn single_next(&mut self, avoid_s: f64, wait_s: f64) {
        let t = self.t();
        self.single_wait = t + wait_s;
        let ids: Vec<(u64, f64)> = self.channels.iter().map(|c| (c.id, c.f)).collect();
        for (id, f) in ids {
            self.single_avoid.push((f, t + avoid_s));
            self.close(id);
        }
    }

    // ------------------------------------------------------------ channels
    /// Open a channel at f (Hz); it catches up on the last 3 s.
    pub fn open(&mut self, f: f64, pinned: bool) -> Result<u64, Error> {
        let t = self.t();
        let id = self.next_id;
        self.next_id += 1;
        let mut ch = Channel {
            id,
            f,
            pinned,
            st: Steer::new(f, self.cfg.bw / 2.0, OUT_PITCH),
            dec: StreamingDecoder::new(self.model.clone(), self.cfg.reset_after.filter(|_| self.model.meta.needs_idle_reset())),
            opened: t,
            seen: t,
            lines: vec![],
            last_char: -1e9,
            level_db: -120.0,
            nb: Default::default(),
            t0: 0.0,
            nb_hist: Default::default(),
        };
        // catch up on the last 3 s, up to the block being processed (step() feeds that)
        let mut hist = self.recent((3.0 * FS as f64) as usize + self.cur);
        hist.truncate(hist.len().saturating_sub(self.cur));
        // not back into a muted receiver (our own transmission): the decoder would start on
        // digital silence, nothing it was trained on, and lose the next station's first
        // character; it starts where the receiver came back
        let mut run = 0;
        let mut from = 0;
        for (i, v) in hist.iter().enumerate() {
            run = if v.abs() < 1e-7 { run + 1 } else { 0 };
            if run >= FS / 10 {
                from = i + 1;
            }
        }
        hist.drain(..from);
        ch.t0 = t - hist.len() as f64 / FS as f64;
        if self.record_events {
            ch.dec.events = Some(vec![]);
        }
        if !hist.is_empty() {
            feed(&mut ch, &hist, t)?;
        }
        self.channels.push(ch);
        self.trim_spec();
        Ok(id)
    }

    fn trim_spec(&mut self) {
        let keep = self.spec_frames();
        for ch in self.channels.iter_mut() {
            let n = ch.dec.spec_out.len();
            if n > keep {
                ch.dec.spec_out.drain(..n - keep);
            }
        }
    }

    pub fn close(&mut self, id: u64) {
        if let Some(i) = self.channels.iter().position(|c| c.id == id) {
            let ch = self.channels.remove(i);
            let text = ch.text_lines().into_iter().filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" / ");
            if !text.is_empty() {
                self.closed.push(Closed { t: ch.opened, f: ch.f, text });
            }
        }
    }

    /// Single-channel mode: one pinned channel at f (Hz), replacing any other.
    pub fn set_single(&mut self, f: f64) -> Result<u64, Error> {
        self.mode = Mode::Single;
        let ids: Vec<u64> = self.channels.iter().map(|c| c.id).collect();
        for id in ids {
            self.close(id);
        }
        self.open(f, true)
    }

    /// Single mode, automatic: drop every channel and lock onto the next station to appear.
    pub fn set_single_auto(&mut self) {
        self.mode = Mode::Single;
        self.single_avoid.clear();
        self.single_wait = 0.0;
        let ids: Vec<u64> = self.channels.iter().map(|c| c.id).collect();
        for id in ids {
            self.close(id);
        }
    }

    pub fn set_skimmer(&mut self) {
        self.mode = Mode::Skimmer;
        for ch in self.channels.iter_mut() {
            ch.pinned = false;
        }
    }

/// Every channel's decoder starts afresh (e.g. when our own transmission ends: the receiver
    /// was muted, and the next calls should be heard from their first character).
    pub fn reset_decoders(&mut self) -> Result<(), Error> {
        for ch in self.channels.iter_mut() {
            ch.dec.reset()?;
        }
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), Error> {
        let t = self.t();
        for ch in self.channels.iter_mut() {
            let s = ch.dec.flush()?;
            let c = take_conf(ch, &s);
            add_text(ch, &s, &c, t);
        }
        Ok(())
    }

    /// Call after `push` to bound the per-channel spectrogram history.
    pub fn tidy(&mut self) {
        self.trim_spec();
    }
}

fn feed(ch: &mut Channel, x: &[f32], t: f64) -> Result<(), Error> {
    let (y, nb) = ch.st.process(x);
    ch.nb.push_back(nb);
    while ch.nb.len() > 10 {
        ch.nb.pop_front();
    }
    ch.level_db = 10.0 * (ch.nb.iter().copied().fold(0.0, f64::max) + 1e-12).log10();
    ch.nb_hist.push_back((t, nb));
    while ch.nb_hist.len() > 300 {
        ch.nb_hist.pop_front();
    }
    let s = ch.dec.push(&y)?;
    let c = take_conf(ch, &s);
    add_text(ch, &s, &c, t);
    Ok(())
}

/// The confidences of the characters in `s` (the last ones the decoder recorded: a reset's
/// replay may have recorded more than it returned).
fn take_conf(ch: &mut Channel, s: &str) -> Vec<u8> {
    let n = s.chars().count();
    let c = std::mem::take(&mut ch.dec.conf_out);
    let mut c = c[c.len().saturating_sub(n)..].to_vec();
    while c.len() < n {
        c.insert(0, 100);
    }
    c
}

fn add_text(ch: &mut Channel, s: &str, conf: &[u8], t: f64) {
    if s.is_empty() {
        return;
    }
    let (mut s, mut conf) = (s, conf);
    if !s.trim().is_empty() {
        if ch.lines.is_empty() || t - ch.last_char > LINE_GAP {
            ch.lines.push(Line { t, text: String::new(), conf: vec![] });
            let trimmed = s.trim_start();
            conf = &conf[(s.chars().count() - trimmed.chars().count()).min(conf.len())..];
            s = trimmed;
        }
        ch.last_char = t;
        ch.seen = t;
    }
    if let Some(l) = ch.lines.last_mut() {
        l.text += s;
        l.conf.extend_from_slice(conf);
    }
}

fn hanning(n: usize) -> Vec<f64> {
    // np.hanning(n): symmetric
    (0..n).map(|k| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / (n - 1) as f64).cos()).collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Number of bins in a decoder input frame (re-exported for displays).
pub const SPEC_BINS: usize = BINS;
