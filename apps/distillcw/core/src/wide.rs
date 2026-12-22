//! Wideband: every CW signal in a span of one complex IQ stream (a SpyServer's, say 7.000-7.060
//! MHz at 114 kS/s), each sub-band of it worked by its own [`Engine`] in skimmer mode.
//!
//! ```text
//! IQ @ Fs ─► AnalysisBank (polyphase filter bank, M sub-bands S = Fs/M apart, each at R = 4Fs/M)
//!              │ sub-band b, centred on centre + b·S
//!              ▼
//!            Resampler R → 3200 Hz (complex) ─► sharp low-pass ±PASS ─► ×e^{+j2π·AUDIO_CENTRE·t} ─► Re
//!              = 3200 Hz audio, the sub-band's centre at AUDIO_CENTRE ─► Engine (band: centre ± S/2)
//! ```
//!
//! Each Engine opens channels only in its own S Hz (its `lo..hi`), so a signal is decoded by one
//! Engine only. The audio it gets reaches PASS Hz either side of the centre, S/2 + 350 Hz: its
//! detector sees the stations up to 350 Hz past its band (`Config::look`), so it knows the keying
//! sidebands and skirts of a strong one next door for what they are, and a channel near the edge
//! has clean audio around it.
//!
//! The analysis bank is the one of mfsk-core's `iq/pfb.rs`, by the same author, relicensed MIT for
//! DistillCW (2026-12-21); here 4x oversampled (a hop of M/4, so that a sub-band reaches well past
//! its neighbours' centres), sub-bands about 600 Hz apart, out at 3200 Hz.

use std::sync::Arc;

use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use crate::decoder::{Error, Model};
use crate::engine::{Config, Engine};
use crate::FS;

/// Where a sub-band's centre lands in its Engine's audio, Hz (17/64 of FS: the mixer's phase
/// repeats every 64 samples).
pub const AUDIO_CENTRE: f64 = 850.0;
/// The audio passes this far from the sub-band's centre, Hz (flat), ...
const PASS: f64 = 650.0;
/// ... and is cut from this far (from `AUDIO_CENTRE + STOP` = 1600 Hz up it would fold).
const STOP: f64 = 750.0;
/// Rejection of every filter, dB.
const REJECT_DB: f64 = 70.0;
/// Sub-band spacing aimed for, Hz.
const TARGET_SPACING: f64 = 600.0;
/// Oversampling: a sub-band's rate over the spacing (the hop is M / OVER).
const OVER: usize = 4;

/// Kaiser window order and beta for `atten` dB over a transition of `dw` (cycles per sample).
fn kaiser_order(atten: f64, dw: f64) -> (usize, f64) {
    let n = ((atten - 7.95) / (14.36 * dw)).ceil() as usize + 1;
    let beta = if atten > 50.0 {
        0.1102 * (atten - 8.7)
    } else if atten >= 21.0 {
        0.5842 * (atten - 21.0).powf(0.4) + 0.07886 * (atten - 21.0)
    } else {
        0.0
    };
    (n | 1, beta)
}

fn bessel_i0(x: f64) -> f64 {
    let (mut s, mut t) = (1.0, 1.0);
    for k in 1..50 {
        t *= (x / (2.0 * k as f64)).powi(2);
        s += t;
        if t < 1e-12 * s {
            break;
        }
    }
    s
}

/// A low-pass of `n` taps cutting at `fc` (cycles per sample), Kaiser `beta`, unity DC gain.
fn lowpass(n: usize, fc: f64, beta: f64) -> Vec<f32> {
    let m = (n - 1) as f64;
    let i0b = bessel_i0(beta);
    let h: Vec<f64> = (0..n)
        .map(|i| {
            let k = i as f64 - m / 2.0;
            let sinc = if k == 0.0 { 2.0 * fc } else { (2.0 * std::f64::consts::PI * fc * k).sin() / (std::f64::consts::PI * k) };
            let r = if m > 0.0 { 2.0 * i as f64 / m - 1.0 } else { 0.0 };
            sinc * bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b
        })
        .collect();
    let s: f64 = h.iter().sum();
    h.iter().map(|v| (v / s) as f32).collect()
}

/// The bank for a rate: `M` (a multiple of OVER) sub-bands nearest `TARGET_SPACING` apart, `K` taps
/// per branch.
#[derive(Clone, Debug)]
pub struct Plan {
    pub m: usize,
    pub spacing: f64,
    pub sub_rate: f64,
    pub k: usize,
    taps: Vec<f32>,
}

impl Plan {
    pub fn new(fs: u32) -> Self {
        let m = (((fs as f64 / TARGET_SPACING) / OVER as f64).round() as usize * OVER).max(OVER);
        let spacing = fs as f64 / m as f64;
        let sub_rate = OVER as f64 * fs as f64 / m as f64;
        // flat to PASS (and a little) from the centre; from `sub_rate - STOP` on, what folds lands
        // beyond STOP, where the sharp filter cuts
        let pass = PASS + 50.0;
        let stop = sub_rate - STOP - 25.0;
        let (n, beta) = kaiser_order(REJECT_DB, (stop - pass) / fs as f64);
        let k = (n - 1).div_ceil(m) + 1;
        let mut taps = lowpass(m * (k - 1) + 1, (pass + stop) / 2.0 / fs as f64, beta);
        // the bank sums M·K taps per sub-band sample: a branch gain of M keeps a tone's level
        for t in taps.iter_mut() {
            *t *= m as f32;
        }
        taps.resize(m * k, 0.0);
        Self { m, spacing, sub_rate, k, taps }
    }
}

/// Every hop of M/OVER input samples, all M sub-bands' next sample (port of mfsk-core's).
struct AnalysisBank {
    m: usize,
    hop: usize,
    g: Vec<f32>,
    hist: Vec<Complex32>,
    t: Option<u64>,
    delay: u64,
    u: Vec<Complex32>,
    twiddle: Vec<Complex32>,
    ifft: Arc<dyn Fft<f32>>,
}

const HIST_MARGIN: usize = 8192;

impl AnalysisBank {
    fn new(plan: &Plan) -> Self {
        let (m, k) = (plan.m, plan.k);
        let l = m * k;
        let twiddle = (0..m)
            .map(|q| {
                let w = -std::f64::consts::TAU * q as f64 / m as f64;
                Complex32::new(w.cos() as f32, w.sin() as f32)
            })
            .collect();
        let mut hist = Vec::with_capacity(l + HIST_MARGIN);
        hist.resize(l, Complex32::new(0.0, 0.0));
        Self {
            m,
            hop: m / OVER,
            g: plan.taps.iter().rev().copied().collect(),
            hist,
            t: None,
            delay: ((k - 1) * (m / 2)) as u64,
            u: vec![Complex32::new(0.0, 0.0); m],
            twiddle,
            ifft: FftPlanner::new().plan_fft_inverse(m),
        }
    }

    /// Push one sample; `true` with all M sub-bands' next sample in `out` (sub-band `b` centred on
    /// `b·S`, `b > M/2` the negative ones).
    fn push(&mut self, x: Complex32, out: &mut [Complex32]) -> bool {
        let l = self.g.len();
        if self.hist.len() == self.hist.capacity() {
            let keep = self.hist.len() - (l - 1);
            self.hist.drain(..keep);
        }
        self.hist.push(x);
        let t = self.t.map_or(0, |t| t + 1);
        self.t = Some(t);
        if t < self.delay || (t - self.delay) % self.hop as u64 != 0 {
            return false;
        }
        let win = &self.hist[self.hist.len() - l..];
        self.u.fill(Complex32::new(0.0, 0.0));
        let m = self.m;
        for (gc, wc) in self.g.chunks_exact(m).zip(win.chunks_exact(m)) {
            for q in 0..m {
                self.u[m - 1 - q] += wc[q] * gc[q];
            }
        }
        self.ifft.process(&mut self.u);
        let tm = (t % m as u64) as usize;
        for (b, (o, y)) in out.iter_mut().zip(&self.u).enumerate() {
            *o = *y * self.twiddle[(b * tm) % m];
        }
        true
    }
}

/// Complex samples at `rin` to `FS`: windowed sinc from a table of `PHASES` phases.
struct Resampler {
    step: f64,
    pos: f64,
    buf: Vec<Complex32>,
    table: Vec<f32>,
}

const HALF: usize = 8;
const PHASES: usize = 256;

impl Resampler {
    fn new(rin: f64) -> Self {
        let fc = 0.5 * (FS as f64 / rin).min(1.0) * 0.95;
        let beta = 7.0;
        let i0b = bessel_i0(beta);
        let mut table = vec![0.0f32; PHASES * 2 * HALF];
        for p in 0..PHASES {
            let frac = p as f64 / PHASES as f64;
            let mut s = 0.0;
            for j in 0..2 * HALF {
                let x = j as f64 - (HALF as f64 - 1.0) - frac;
                let sinc = if x == 0.0 { 2.0 * fc } else { (2.0 * std::f64::consts::PI * fc * x).sin() / (std::f64::consts::PI * x) };
                let r = x / HALF as f64;
                let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b;
                table[p * 2 * HALF + j] = (sinc * w) as f32;
                s += sinc * w;
            }
            for j in 0..2 * HALF {
                table[p * 2 * HALF + j] /= s as f32;
            }
        }
        Self { step: rin / FS as f64, pos: HALF as f64 - 1.0, buf: vec![Complex32::new(0.0, 0.0); HALF], table }
    }

    fn process(&mut self, x: &[Complex32], out: &mut Vec<Complex32>) {
        self.buf.extend_from_slice(x);
        while self.pos + HALF as f64 + 1.0 < self.buf.len() as f64 {
            let i = self.pos.floor() as usize;
            let p = (((self.pos - i as f64) * PHASES as f64) as usize).min(PHASES - 1);
            let taps = &self.table[p * 2 * HALF..(p + 1) * 2 * HALF];
            let base = i + 1 - HALF;
            let mut acc = Complex32::new(0.0, 0.0);
            for (j, &h) in taps.iter().enumerate() {
                acc += self.buf[base + j] * h;
            }
            out.push(acc);
            self.pos += self.step;
        }
        let drop = (self.pos.floor() as usize).saturating_sub(HALF);
        if drop > 0 {
            self.buf.drain(..drop);
            self.pos -= drop as f64;
        }
    }
}

/// A sub-band and its Engine.
pub struct Sub {
    /// its number from the stream's centre (negative below)
    pub b: i64,
    /// its centre, Hz (absolute)
    pub centre_hz: f64,
    band: usize,
    rs: Resampler,
    fir: Vec<f32>,
    /// `fir` in the order its products are summed (newest sample first)
    taps: crate::fir::Taps,
    fir_hist: Vec<Complex32>,
    n: usize,
    inbuf: Vec<Complex32>,
    pub engine: Engine,
    /// its audio, kept when asked (`Wide::dump`)
    pub dump: Option<Vec<f32>>,
    /// how long its last run took (s), to hand the busiest out first
    cost: f32,
}

impl Sub {
    /// The sub-band's samples so far through to its Engine.
    fn run(&mut self, mix: &[Complex32]) -> Result<(), Error> {
        let mut c = Vec::with_capacity(self.inbuf.len() * 2);
        self.rs.process(&self.inbuf, &mut c);
        self.inbuf.clear();
        let l = self.fir.len();
        // the history holds the last l - 1 samples (it starts with that many zeros)
        let keep = self.fir_hist.len() - (l - 1);
        self.fir_hist.drain(..keep);
        self.fir_hist.extend_from_slice(&c);
        let mut y = Vec::with_capacity(c.len());
        self.taps.run(&self.fir_hist, c.len(), &mut y);
        let mut audio = Vec::with_capacity(c.len());
        for acc in y {
            let y = acc * mix[self.n % mix.len()];
            self.n += 1;
            audio.push(y.re);
        }
        if let Some(d) = self.dump.as_mut() {
            d.extend_from_slice(&audio);
        }
        self.engine.push(&audio)?;
        self.engine.wf_rows.clear();
        Ok(())
    }
}

/// Every CW signal between `lo_hz` and `hi_hz` of an IQ stream at `fs` centred on `centre_hz`.
pub struct Wide {
    pub plan: Plan,
    bank: AnalysisBank,
    pub subs: Vec<Sub>,
    ybuf: Vec<Complex32>,
    mix: Vec<Complex32>,
    /// sub-band samples gathered before the Engines run (they run on blocks)
    pending: usize,
}

impl Wide {
    pub fn new(model: Arc<Model>, cfg: Config, fs: u32, centre_hz: f64, lo_hz: f64, hi_hz: f64) -> Result<Self, Error> {
        let plan = Plan::new(fs);
        let s = plan.spacing;
        let half = plan.m as i64 / 2;
        let (n, beta) = kaiser_order(REJECT_DB, (STOP - PASS) / FS as f64);
        let fir = lowpass(n, (PASS + STOP) / 2.0 / FS as f64, beta);
        let mut subs = vec![];
        for b in -(half - 1)..half {
            let c = centre_hz + b as f64 * s;
            // its own S Hz must lie within the span (and well inside the stream)
            if c + s / 2.0 < lo_hz || c - s / 2.0 > hi_hz || (b.abs() as f64 + 0.5) * s > fs as f64 * 0.45 {
                continue;
            }
            let band = if b < 0 { (b + plan.m as i64) as usize } else { b as usize };
            let mut c_cfg = cfg.clone();
            c_cfg.lo = AUDIO_CENTRE - s / 2.0;
            c_cfg.hi = AUDIO_CENTRE + s / 2.0;
            c_cfg.look = Some((AUDIO_CENTRE - PASS, AUDIO_CENTRE + PASS));
            c_cfg.tx_detect = false; // an SDR's IQ never goes quiet for our transmission
            subs.push(Sub {
                b,
                centre_hz: c,
                band,
                rs: Resampler::new(plan.sub_rate),
                taps: crate::fir::Taps::new((0..fir.len()).rev().map(|k| (k, fir[k]))),
                fir: fir.clone(),
                fir_hist: vec![Complex32::new(0.0, 0.0); n],
                n: 0,
                inbuf: vec![],
                engine: Engine::new(model.clone(), c_cfg),
                dump: None,
                cost: 0.0,
            });
        }
        if subs.is_empty() {
            return Err("no sub-band in the span".into());
        }
        let mix = (0..64)
            .map(|k| {
                let w = std::f64::consts::TAU * AUDIO_CENTRE * k as f64 / FS as f64;
                Complex32::new(w.cos() as f32, w.sin() as f32)
            })
            .collect();
        Ok(Self { bank: AnalysisBank::new(&plan), ybuf: vec![Complex32::new(0.0, 0.0); plan.m], plan, subs, mix, pending: 0 })
    }

    /// Absolute frequency of `f` Hz in sub-band `i`'s audio.
    pub fn rf(&self, i: usize, f: f64) -> f64 {
        self.subs[i].centre_hz + f - AUDIO_CENTRE
    }

    /// Push IQ samples; the Engines run on every 0.25 s of sub-band samples, on `threads` threads.
    pub fn push(&mut self, iq: &[Complex32], threads: usize) -> Result<(), Error> {
        for &x in iq {
            if self.bank.push(x, &mut self.ybuf) {
                for s in self.subs.iter_mut() {
                    s.inbuf.push(self.ybuf[s.band]);
                }
                self.pending += 1;
            }
        }
        if self.pending as f64 >= self.plan.sub_rate * 0.25 {
            self.pending = 0;
            self.run(threads)?;
        }
        Ok(())
    }

    fn run(&mut self, threads: usize) -> Result<(), Error> {
        let mix = &self.mix;
        if threads <= 1 {
            for s in self.subs.iter_mut() {
                s.run(mix)?;
            }
            return Ok(());
        }
        // The busy sub-bands sit together (most stations within 30 kHz), so fixed shares left
        // most threads idle: each thread takes the next sub-band, the costliest (last time)
        // first, so the long ones start early and the short ones fill in at the end.
        let mut order: Vec<usize> = (0..self.subs.len()).collect();
        order.sort_by(|&i, &j| self.subs[j].cost.total_cmp(&self.subs[i].cost));
        let slots: Vec<std::sync::Mutex<&mut Sub>> = self.subs.iter_mut().map(std::sync::Mutex::new).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = || -> Result<(), Error> {
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&i) = order.get(k) else { return Ok(()) };
                let mut s = slots[i].lock().map_err(|_| -> Error { "a sub-band thread panicked".into() })?;
                let t0 = std::time::Instant::now();
                s.run(mix)?;
                s.cost = t0.elapsed().as_secs_f32();
            }
        };
        std::thread::scope(|sc| {
            let hs: Vec<_> = (1..threads.min(order.len())).map(|_| sc.spawn(work)).collect();
            let mine = work();
            hs.into_iter().try_for_each(|h| h.join().map_err(|_| -> Error { "a sub-band thread panicked".into() })?)?;
            mine
        })
    }

    pub fn flush(&mut self, threads: usize) -> Result<(), Error> {
        self.run(threads)?;
        for s in self.subs.iter_mut() {
            s.engine.flush()?;
        }
        Ok(())
    }

    /// Everything copied: (time s, absolute Hz, text), closed channels and open ones, by time.
    pub fn lines(&self) -> Vec<(f64, f64, String)> {
        let mut v = vec![];
        for (i, s) in self.subs.iter().enumerate() {
            for c in &s.engine.closed {
                v.push((c.t, self.rf(i, c.f), c.text.clone()));
            }
            for ch in &s.engine.channels {
                for (l, txt) in ch.lines.iter().zip(ch.text_lines()) {
                    v.push((l.t, self.rf(i, ch.f), txt));
                }
            }
        }
        v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tone comes out at full level of every sub-band whose audio reaches it (PASS), and of
    /// none whose stop band holds it.
    #[test]
    fn tone_lands_in_its_sub_band() {
        let fs = 114_000u32;
        let plan = Plan::new(fs);
        assert_eq!(plan.m % OVER, 0);
        let mut bank = AnalysisBank::new(&plan);
        let mut y = vec![Complex32::new(0.0, 0.0); plan.m];
        let f = 3.3 * plan.spacing + 210.0;
        let b0 = (f / plan.spacing).round() as usize;
        let mut pw = vec![0.0f64; plan.m];
        let n = fs as usize;
        for i in 0..n {
            let w = std::f64::consts::TAU * f * i as f64 / fs as f64;
            if bank.push(Complex32::new(w.cos() as f32, w.sin() as f32), &mut y) && i > n / 4 {
                for (p, v) in pw.iter_mut().zip(&y) {
                    *p += v.norm_sqr() as f64;
                }
            }
        }
        let max = pw.iter().cloned().fold(0.0, f64::max);
        let (mut flat, mut cut) = (0, 0);
        for (b, p) in pw.iter().enumerate() {
            let c = if b > plan.m / 2 { b as f64 - plan.m as f64 } else { b as f64 } * plan.spacing;
            let off = (f - c).abs();
            let db = 10.0 * (p / max).log10();
            if off <= PASS {
                assert!(db > -0.5, "sub-band {b} ({off:.0} Hz off): {db:.1} dB");
                flat += 1;
            } else if off >= plan.sub_rate - STOP - 25.0 {
                assert!(db < -REJECT_DB + 5.0, "sub-band {b} ({off:.0} Hz off): {db:.1} dB");
                cut += 1;
            }
        }
        assert!(flat >= 2 && cut > plan.m / 2);
    }
}
