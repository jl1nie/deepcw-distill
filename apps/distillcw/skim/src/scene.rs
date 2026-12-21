//! A synthetic 40 m band in the ALL JA contest, as complex IQ, for the skimmer to be tried and
//! scored on without a radio: written to a file (`examples/allja_iq.rs`) or served live by the
//! stand-in SpyServer (`fake`, `examples/fake_spyserver.rs`).
//!
//! The numbers are RBN's for the 2026 contest (JA skimmers spotting JA stations on 40 m CW,
//! 2026-04-25 12:00 to 04-26 12:00 UTC, 41 725 spots; JARL's 2025 results for scale: 1 869
//! logs, the top 7 MHz CW entry 822 QSOs):
//!
//! - **Runners at once**: 59 (median of 10 min samples), 76 at the 90th percentile, 90 at most
//!   ([`SceneConfig::runners`], default 80). A run lasts minutes to an hour (sessions p75 20 min,
//!   p90 50 min): exponential, mean [`RUN_MEAN_S`]; a runner who stops is replaced by another
//!   elsewhere.
//! - **Where**: [`FREQ_PER_KHZ`], the sessions per kHz from 7.000 to 7.040 MHz (flat from 7.010,
//!   a tenth of that below).
//! - **How strong**: [`SNR_DECILES`], JH4UTP's spot SNRs (the busiest skimmer) less 7 dB, the
//!   offset between RBN's scale and this app's SNR in 2500 Hz measured earlier: median +22 dB,
//!   +55 dB at most.
//! - **How fast**: [`WPM_DECILES`], median 25 wpm.
//! - **How close**: runners keep apart as operators do (a new one is placed where nobody is
//!   within a distance drawn from [`SPACING_HZ`]); RBN's busiest skimmer had the nearest other
//!   station 300 Hz away at the median, within 100 Hz for 5 %.
//!
//! **How busy**: a CQ is answered 3 times in 10 ([`SceneConfig::answer`]), about 65 QSOs an hour a
//! runner (0.5 gave 110: JARL's top 7 MHz CW entry of 2025 made 822 in 24 h).
//!
//! A runner calls `CQ TEST JA1ABC JA1ABC TEST`, `CQ TEST JA1ABC TEST` or `TEST JA1ABC`; with
//! [`SceneConfig::answer`] a caller answers near his frequency (sometimes two), and the QSO goes
//! `JH1XYZ` / `JH1XYZ 5NN 10H` / `R 5NN 25M` / `TU` (or `TU JA1ABC TEST`). The exchange is the
//! prefecture (or Hokkaido district) number matching the call area and the power code.
//!
//! Every transmission is a keyed carrier (the demo's keying: jitter, weighted dahs, ramps of
//! 2-8 ms) with a slow fade for some, in white noise. The truth ([`Scene::truth`]) lists every
//! station and where it was.

use std::collections::VecDeque;
use std::f64::consts::TAU;

use distillcw_core::demo::{envelope, Keying, Rng};
use distillcw_core::FS;
use num_complex::Complex32;

/// Sessions per kHz, 7000-7039 kHz (RBN, ALL JA 2026, 40 m).
pub const FREQ_PER_KHZ: [u32; 40] = [
    1, 11, 36, 28, 18, 34, 46, 49, 40, 27, 132, 165, 124, 154, 136, 121, 162, 135, 139, 146, 153, 136, 141, 151, 126, 135, 100, 117, 119, 110, 100, 125, 107, 138, 109,
    131, 150, 160, 123, 111,
];
/// SNR in 2500 Hz, dB, at 0, 10, ..., 100 %.
pub const SNR_DECILES: [f64; 11] = [-6.0, 10.0, 15.0, 18.0, 20.0, 22.0, 24.0, 26.0, 29.0, 33.0, 55.0];
/// Speed, wpm, at 0, 10, ..., 100 %.
pub const WPM_DECILES: [f64; 11] = [12.0, 21.0, 22.0, 23.0, 24.0, 25.0, 25.0, 26.0, 28.0, 29.0, 39.0];
/// A new runner keeps this far from every other, Hz: drawn uniformly from this range.
pub const SPACING_HZ: (f64, f64) = (60.0, 400.0);
/// A run lasts this long on average, s.
pub const RUN_MEAN_S: f64 = 20.0 * 60.0;

/// JARL's numbers by call area: (area digit, numbers). Hokkaido's districts are 101-114.
const PREFECTURES: [(u8, &[u32]); 10] = [
    (0, &[8, 9]),
    (1, &[10, 11, 12, 13, 14, 15, 16, 17]),
    (2, &[18, 19, 20, 21]),
    (3, &[22, 23, 24, 25, 26, 27]),
    (4, &[31, 32, 33, 34, 35]),
    (5, &[36, 37, 38, 39]),
    (6, &[40, 41, 42, 43, 44, 45, 46, 47]),
    (7, &[2, 3, 4, 5, 6, 7]),
    (8, &[101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114]),
    (9, &[28, 29, 30]),
];
/// Licences by call area, roughly as the population.
const AREA_WEIGHT: [f64; 10] = [5.0, 30.0, 12.0, 15.0, 6.0, 3.0, 9.0, 7.0, 5.0, 3.0];
const PREFIXES: [&str; 20] = ["JA", "JE", "JF", "JG", "JH", "JI", "JJ", "JK", "JL", "JM", "JN", "JO", "JP", "JQ", "JR", "JS", "7K", "7L", "7M", "7N"];

#[derive(Clone, Debug)]
pub struct SceneConfig {
    /// runners on the band at once
    pub runners: usize,
    /// chance that a CQ is answered
    pub answer: f64,
    /// chance that an answered CQ is answered by two
    pub two_callers: f64,
    /// stations with a slow fade
    pub qsb: f64,
    pub seed: u64,
}

impl Default for SceneConfig {
    fn default() -> Self {
        Self { runners: 80, answer: 0.3, two_callers: 0.15, qsb: 0.3, seed: 1 }
    }
}

/// A station on the band: a runner, or a caller for one QSO.
#[derive(Clone, Debug)]
pub struct Station {
    pub call: String,
    pub hz: f64,
    pub snr_db: f64,
    pub wpm: f64,
    pub runner: bool,
    /// first and last second on the air
    pub from: f64,
    pub to: f64,
}

impl Station {
    /// One line of the truth file: `R|C CALL HZ SNR WPM FROM TO`.
    pub fn line(&self) -> String {
        format!("{} {} {:.1} {:.1} {:.1} {:.1} {:.1}", if self.runner { 'R' } else { 'C' }, self.call, self.hz, self.snr_db, self.wpm, self.from, self.to)
    }
}

/// One transmission: an envelope at FS from `t0` on the station's carrier.
struct Tx {
    t0: f64,
    env: Vec<f32>,
    /// carrier amplitude (noise is unit complex power at the stream's rate)
    amp: f64,
    hz: f64,
    phase: f64,
    /// fade: depth, period s, phase
    qsb: (f64, f64, f64),
}

impl Tx {
    fn end(&self) -> f64 {
        self.t0 + self.env.len() as f64 / FS as f64
    }
}

/// What a runner does next.
enum Step {
    Cq,
    /// wait for an answer until this time; `callers` were scheduled
    Listen { callers: Vec<usize> },
}

struct Runner {
    st: usize,
    exch: String,
    /// stream time its next transmission may start
    free: f64,
    step: Step,
    /// when the run ends (at its next CQ)
    quit_at: f64,
}

pub struct Scene {
    cfg: SceneConfig,
    r: Rng,
    pub stations: Vec<Station>,
    runners: Vec<Runner>,
    txs: VecDeque<Tx>,
    /// per station: its keying and exchange (callers too)
    keys: Vec<(Keying, String, (f64, f64, f64))>,
    /// samples given so far, and the stream's rate and centre they were given at
    n: u64,
}

fn decile(r: &mut Rng, d: &[f64; 11]) -> f64 {
    let u = r.random() * 10.0;
    let i = (u as usize).min(9);
    d[i] + (d[i + 1] - d[i]) * (u - i as f64)
}

/// A JA callsign (and its call area digit).
pub fn ja_call(r: &mut Rng) -> (String, u8) {
    let total: f64 = AREA_WEIGHT.iter().sum();
    let mut u = r.random() * total;
    let mut area = 0u8;
    for (i, w) in AREA_WEIGHT.iter().enumerate() {
        if u < *w {
            area = i as u8;
            break;
        }
        u -= w;
    }
    let p = PREFIXES[r.below(PREFIXES.len())];
    let n = if p.starts_with('J') && r.random() < 0.3 { 2 } else { 3 };
    let s: String = (0..n).map(|_| (b'A' + r.below(26) as u8) as char).collect();
    (format!("{p}{area}{s}"), area)
}

/// The ALL JA exchange for a station in `area`: number and power (`10H`, `107M`).
fn exchange(r: &mut Rng, area: u8) -> String {
    let nums = PREFECTURES[area as usize].1;
    let power = ["H", "M", "M", "L", "P"][r.below(5)];
    format!("{:02}{power}", nums[r.below(nums.len())])
}

impl Scene {
    pub fn new(cfg: SceneConfig) -> Self {
        let mut s = Self { r: Rng::new(cfg.seed), stations: vec![], runners: vec![], txs: VecDeque::new(), keys: vec![], n: 0, cfg };
        for _ in 0..s.cfg.runners {
            s.new_runner(0.0);
        }
        s
    }

    /// Every station on the band so far.
    pub fn truth(&self) -> &[Station] {
        &self.stations
    }

    fn new_station(&mut self, hz: f64, runner: bool, t: f64) -> usize {
        let r = &mut self.r;
        let (call, area) = loop {
            let c = ja_call(r);
            if !self.stations.iter().any(|s| s.call == c.0) {
                break c;
            }
        };
        let mut key = Keying::caller(r);
        key.wpm = decile(r, &WPM_DECILES);
        let exch = exchange(r, area);
        let qsb = if r.random() < self.cfg.qsb { (r.uniform(0.2, 0.6), r.uniform(8.0, 30.0), r.uniform(0.0, TAU)) } else { (0.0, 1.0, 0.0) };
        let snr_db = decile(r, &SNR_DECILES);
        self.stations.push(Station { call, hz, snr_db, wpm: key.wpm, runner, from: t, to: t });
        self.keys.push((key, exch, qsb));
        self.stations.len() - 1
    }

    /// A frequency by RBN's density, clear of every running station by the spacing drawn.
    fn runner_hz(&mut self, t: f64) -> f64 {
        let total: u32 = FREQ_PER_KHZ.iter().sum();
        for _ in 0..1000 {
            let mut u = self.r.below(total as usize) as u32;
            let mut k = 0;
            while u >= FREQ_PER_KHZ[k] {
                u -= FREQ_PER_KHZ[k];
                k += 1;
            }
            let hz = 7_000_000.0 + (k as f64 + self.r.random()) * 1000.0;
            let gap = self.r.uniform(SPACING_HZ.0, SPACING_HZ.1);
            if self.runners.iter().all(|ru| (self.stations[ru.st].hz - hz).abs() >= gap || self.stations[ru.st].to < t) {
                return hz;
            }
        }
        7_010_000.0 + self.r.random() * 30_000.0
    }

    fn new_runner(&mut self, t: f64) {
        let hz = self.runner_hz(t);
        let st = self.new_station(hz, true, t);
        let exch = self.keys[st].1.clone();
        let quit = t + self.r.exponential(RUN_MEAN_S);
        // runners already on the band at the start are part-way through their run and their cycle
        let free = t + self.r.uniform(0.0, 6.0);
        self.runners.push(Runner { st, exch, free, step: Step::Cq, quit_at: quit });
    }

    /// Schedule `text` from station `st` at `t0`; the time it ends.
    fn send(&mut self, st: usize, t0: f64, text: &str) -> f64 {
        let key = self.keys[st].0.clone();
        let (env, _) = envelope(&mut self.r, text, &key);
        let s = &mut self.stations[st];
        let amp = 10f64.powf(s.snr_db / 20.0);
        let tx = Tx { t0, amp, hz: s.hz, phase: self.r.uniform(0.0, TAU), qsb: self.keys[st].2, env };
        let end = tx.end();
        s.to = s.to.max(end);
        self.txs.push_back(tx);
        end
    }

    /// `send` after a gap drawn from `gap`, s.
    fn send_after(&mut self, st: usize, t: f64, gap: (f64, f64), text: &str) -> f64 {
        let t0 = t + self.r.uniform(gap.0, gap.1);
        self.send(st, t0, text)
    }

    /// Plan every runner up to `until` (stream seconds).
    fn plan(&mut self, until: f64) {
        for i in 0..self.runners.len() {
            while self.runners[i].free < until {
                self.runner_step(i);
            }
        }
        self.txs.make_contiguous().sort_by(|a, b| a.t0.total_cmp(&b.t0));
    }

    fn runner_step(&mut self, i: usize) {
        let t = self.runners[i].free;
        if t >= self.runners[i].quit_at && matches!(self.runners[i].step, Step::Cq) {
            // QRT; someone else starts elsewhere a little later
            let later = t + self.r.uniform(5.0, 60.0);
            // the new runner goes last; this slot now holds the next one
            self.runners.remove(i);
            self.new_runner(later);
            return;
        }
        let st = self.runners[i].st;
        let call = self.stations[st].call.clone();
        match std::mem::replace(&mut self.runners[i].step, Step::Cq) {
            Step::Cq => {
                let u = self.r.random();
                let text = if u < 0.5 { format!("CQ TEST {call} {call} TEST") } else if u < 0.8 { format!("CQ TEST {call} TEST") } else { format!("TEST {call}") };
                let end = self.send(st, t, &text);
                let callers = self.answer(st, end);
                self.runners[i].free = end + self.r.uniform(1.2, 2.5);
                self.runners[i].step = Step::Listen { callers };
            }
            Step::Listen { callers } => {
                if callers.is_empty() {
                    self.runners[i].free = t;
                    self.runners[i].step = Step::Cq;
                    // `step` runs again at the same time with a CQ
                    return;
                }
                // the strongest caller is worked; his call has ended by `t`
                let c = *callers.iter().max_by(|&&a, &&b| self.stations[a].snr_db.total_cmp(&self.stations[b].snr_db)).unwrap();
                let ccall = self.stations[c].call.clone();
                let exch = self.runners[i].exch.clone();
                let start = t.max(self.stations[c].to + self.r.uniform(0.2, 0.6));
                let e1 = self.send(st, start, &format!("{ccall} 5NN {exch}"));
                let cex = self.keys[c].1.clone();
                let u = self.r.random();
                let reply = if u < 0.4 { format!("R 5NN {cex}") } else if u < 0.8 { format!("5NN {cex}") } else { format!("TU 5NN {cex}") };
                let e2 = self.send_after(c, e1, (0.3, 0.8), &reply);
                let e3 = if self.r.random() < 0.5 {
                    self.send_after(st, e2, (0.2, 0.6), "TU")
                } else {
                    // `TU JA1ABC TEST` stands for the next CQ
                    let e = self.send_after(st, e2, (0.2, 0.6), &format!("TU {call} TEST"));
                    let callers = self.answer(st, e);
                    self.runners[i].free = e + self.r.uniform(1.2, 2.5);
                    self.runners[i].step = Step::Listen { callers };
                    return;
                };
                self.runners[i].free = e3 + self.r.uniform(0.1, 0.5);
                self.runners[i].step = Step::Cq;
            }
        }
    }

    /// Callers answering a CQ of `runner` that ended at `t`: none, one, or two.
    fn answer(&mut self, runner: usize, t: f64) -> Vec<usize> {
        if self.r.random() >= self.cfg.answer {
            return vec![];
        }
        let n = if self.r.random() < self.cfg.two_callers { 2 } else { 1 };
        let mut v = vec![];
        for _ in 0..n {
            // zero-beat within a few tens of Hz
            let hz = self.stations[runner].hz + 25.0 * self.r.normal();
            let c = self.new_station(hz, false, t);
            let call = self.stations[c].call.clone();
            let text = if self.r.random() < 0.3 { format!("{call} {call}") } else { call };
            self.send_after(c, t, (0.3, 1.0), &text);
            v.push(c);
        }
        v
    }

    /// The next `out.len()` samples of the band at `rate` S/s centred on `centre_hz`, noise of
    /// unit complex power, so a signal's SNR is its power over `2500 / rate`.
    pub fn fill(&mut self, rate: f64, centre_hz: f64, noise: &mut Rng, out: &mut [Complex32]) {
        let t0 = self.n as f64 / rate;
        let t1 = (self.n + out.len() as u64) as f64 / rate;
        self.plan(t1 + 1.0);
        let k = (2500.0 / rate).sqrt();
        let half = std::f64::consts::FRAC_1_SQRT_2;
        for v in out.iter_mut() {
            *v = Complex32::new((noise.normal() * half) as f32, (noise.normal() * half) as f32);
        }
        for tx in self.txs.iter() {
            if tx.t0 >= t1 {
                break;
            }
            let (a, b) = (tx.t0.max(t0), tx.end().min(t1));
            if a >= b {
                continue;
            }
            let w = TAU * (tx.hz - centre_hz) / rate;
            let i0 = ((a - t0) * rate).ceil() as usize;
            let i1 = (((b - t0) * rate).floor() as usize + 1).min(out.len());
            // the carrier's phasor, turned a sample at a time (f64: no drift over a block)
            let step = num_complex::Complex64::from_polar(1.0, w);
            let mut ph = num_complex::Complex64::from_polar(1.0, tx.phase + w * (self.n + i0 as u64) as f64);
            for (i, v) in out.iter_mut().enumerate().take(i1).skip(i0) {
                let t = t0 + i as f64 / rate;
                let x = (t - tx.t0) * FS as f64;
                let j = x as usize;
                let f = x - j as f64;
                let e0 = *tx.env.get(j).unwrap_or(&0.0) as f64;
                let e1 = *tx.env.get(j + 1).unwrap_or(&0.0) as f64;
                let mut g = tx.amp * k * (e0 + (e1 - e0) * f);
                if tx.qsb.0 > 0.0 {
                    g *= 1.0 - tx.qsb.0 * (0.5 + 0.5 * (TAU * t / tx.qsb.1 + tx.qsb.2).sin());
                }
                *v += Complex32::new((g * ph.re) as f32, (g * ph.im) as f32);
                ph *= step;
            }
        }
        // done with what has ended
        self.txs.retain(|tx| tx.end() >= t1);
        self.n += out.len() as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_and_exchanges() {
        let mut r = Rng::new(3);
        for _ in 0..200 {
            let (c, area) = ja_call(&mut r);
            assert!(crate::spot::is_call(&c), "{c}");
            let e = exchange(&mut r, area);
            assert!(!crate::spot::is_call(&e), "{e}");
        }
    }

    /// Runners spread as RBN saw them: within 7.000-7.040 MHz, mostly above 7.010, nearest
    /// neighbour a few hundred Hz away and seldom within 100 Hz.
    #[test]
    fn runners_spread_like_rbn() {
        let s = Scene::new(SceneConfig::default());
        let hz: Vec<f64> = s.runners.iter().map(|r| s.stations[r.st].hz).collect();
        assert!(hz.iter().all(|&f| (7_000_000.0..7_040_000.0).contains(&f)));
        assert!(hz.iter().filter(|&&f| f >= 7_010_000.0).count() as f64 > 0.85 * hz.len() as f64);
        let mut nn: Vec<f64> = hz.iter().map(|&f| hz.iter().filter(|&&g| g != f).map(|&g| (g - f).abs()).fold(f64::MAX, f64::min)).collect();
        nn.sort_by(f64::total_cmp);
        let med = nn[nn.len() / 2];
        let close = nn.iter().filter(|&&d| d < 100.0).count() as f64 / nn.len() as f64;
        assert!((150.0..450.0).contains(&med), "median nearest {med:.0} Hz");
        assert!(close < 0.12, "{:.0} % within 100 Hz", close * 100.0);
    }

    /// A lone carrier of known SNR comes out at that SNR in 2500 Hz.
    #[test]
    fn snr_scale() {
        let mut s = Scene::new(SceneConfig { runners: 0, ..Default::default() });
        let st = s.new_station(7_010_000.0, true, 0.0);
        s.stations[st].snr_db = 20.0;
        s.txs.push_back(Tx { t0: 0.0, env: vec![1.0; FS as usize * 2], amp: 10.0, hz: 7_010_000.0, phase: 0.0, qsb: (0.0, 1.0, 0.0) });
        let rate = 48_000.0;
        let mut out = vec![Complex32::new(0.0, 0.0); 48_000];
        s.fill(rate, 7_000_000.0, &mut Rng::new(1), &mut out);
        // carrier power by correlation, noise power by the total less it
        let w = TAU * 10_000.0 / rate;
        let c: Complex32 = out.iter().enumerate().map(|(i, v)| v * Complex32::from_polar(1.0, -(w * i as f64) as f32)).sum::<Complex32>() / out.len() as f32;
        let p_sig = c.norm_sqr() as f64;
        let p_all: f64 = out.iter().map(|v| v.norm_sqr() as f64).sum::<f64>() / out.len() as f64;
        let snr = 10.0 * (p_sig / ((p_all - p_sig) * 2500.0 / rate)).log10();
        assert!((snr - 20.0).abs() < 0.3, "{snr:.2} dB");
    }

    /// Runners call CQ and are answered; every transmission's station is in the truth.
    #[test]
    fn a_minute_of_contest() {
        let mut s = Scene::new(SceneConfig { runners: 20, ..Default::default() });
        let rate = 24_000.0;
        let mut out = vec![Complex32::new(0.0, 0.0); 2400];
        let mut nr = Rng::new(2);
        for _ in 0..600 {
            s.fill(rate, 7_025_000.0, &mut nr, &mut out);
        }
        let callers = s.stations.iter().filter(|x| !x.runner).count();
        // 20 runners, a CQ every ~6 s answered 3 times in 10: about 60 callers a minute
        assert!((25..200).contains(&callers), "{callers} callers");
        assert!(s.stations.iter().filter(|x| x.runner).count() >= 20);
    }
}
