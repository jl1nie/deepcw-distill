//! Demo: a simulated DXpedition pileup, worked by a virtual operator who reads only what the
//! skimmer decodes. A port of `deepcw_distill/qsosim.py` (World, Operator, word assembly),
//! with a simpler channel: each caller fades with a sum-of-sinusoids Rayleigh gain instead of
//! the training channel model, and there is no receiver AGC.
//!
//! The world: stations wait in a pool (a backlog at the start, then Poisson arrivals). After
//! each of our CQ / "TU <MY>" / "AGN?" / partial "<frag>?" most of them call, staggered,
//! at their own pitch, level, speed and keying. We send "<CALL> 5NN"; the station answers
//! "TU 5NN" and the like and we log it; a near-miss call usually makes the right station
//! resend its call (sometimes it answers anyway: a busted QSO).
//!
//! The operator: listens until the burst is over (by ear: someone is on the air), takes the
//! callsigns the decoder copied with every character above `theta`, works an S9+ station
//! first, else the earliest; sends a partial call when only a fragment came through.

use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::PI;

use crate::engine::Engine;
use crate::FS;

pub const PITCH: f64 = 700.0;
const MORSE: &[(char, &str)] = &[
    ('A', ".-"), ('B', "-..."), ('C', "-.-."), ('D', "-.."), ('E', "."), ('F', "..-."), ('G', "--."),
    ('H', "...."), ('I', ".."), ('J', ".---"), ('K', "-.-"), ('L', ".-.."), ('M', "--"), ('N', "-."),
    ('O', "---"), ('P', ".--."), ('Q', "--.-"), ('R', ".-."), ('S', "..."), ('T', "-"), ('U', "..-"),
    ('V', "...-"), ('W', ".--"), ('X', "-..-"), ('Y', "-.--"), ('Z', "--.."), ('0', "-----"),
    ('1', ".----"), ('2', "..---"), ('3', "...--"), ('4', "....-"), ('5', "....."), ('6', "-...."),
    ('7', "--..."), ('8', "---.."), ('9', "----."), ('/', "-..-."), ('?', "..--.."), ('.', ".-.-.-"),
    (',', "--..--"),
];
const PREFIXES: &[&str] = &[
    "JA", "JH", "JR", "JE", "JF", "JG", "JI", "JJ", "JK", "JL", "JM", "JN", "JO", "JP", "JQ", "JS", "7K",
    "7L", "8J", "K", "W", "N", "AA", "KH6", "VE", "DL", "G", "F", "I", "EA", "OH", "SM", "UA", "BY", "BV",
    "HL", "VK", "ZL", "PY", "LU",
];
const EXCH: &[&str] = &["5NN", "599", "TU", "R", "QSL", "73", "RR"];

// ------------------------------------------------------------------ random numbers
/// SplitMix64: small, seedable, good enough for a simulation.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn random(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.random()
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.random() * n as f64) as usize % n.max(1)
    }
    pub fn normal(&mut self) -> f64 {
        let u = self.random().max(1e-300);
        let v = self.random();
        (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
    }
    pub fn exponential(&mut self, mean: f64) -> f64 {
        -mean * (1.0 - self.random()).ln()
    }
    fn pick<'a, T>(&mut self, v: &'a [T]) -> &'a T {
        &v[self.below(v.len())]
    }
}

pub fn callsign(r: &mut Rng) -> String {
    let mut c = r.pick(PREFIXES).to_string();
    c += &r.below(10).to_string();
    for _ in 0..1 + r.below(3) {
        c.push((b'A' + r.below(26) as u8) as char);
    }
    if r.random() < 0.08 {
        let s = ["P", "M", "QRP"];
        c += "/";
        if r.random() < 0.75 {
            c += r.pick(&s);
        } else {
            c += &r.below(10).to_string();
        }
    }
    c
}

// ------------------------------------------------------------------ keying
#[derive(Clone)]
pub struct Keying {
    pub wpm: f64,
    dah: f64,
    jitter: f64,
    rise_ms: f64,
    word_stretch: f64,
    word_jitter: f64,
}

impl Keying {
    pub fn exact(wpm: f64) -> Self {
        Self { wpm, dah: 3.0, jitter: 0.0, rise_ms: 5.0, word_stretch: 1.0, word_jitter: 0.0 }
    }

    /// Callers: mostly electronic keyers at 15-25 wpm; a few with jitter, weighted dahs, fast.
    fn caller(r: &mut Rng) -> Self {
        let u = r.random();
        let wpm = if u < 0.75 { r.uniform(15.0, 25.0) } else if u < 0.95 { r.uniform(12.0, 30.0) } else { r.uniform(30.0, 40.0) };
        let mut k = Self::exact(wpm);
        if r.random() < 0.15 {
            k.jitter = r.uniform(0.02, 0.10);
        }
        if r.random() < 0.2 {
            k.dah = r.uniform(2.8, 3.4);
        }
        k.rise_ms = r.uniform(2.0, 8.0);
        if r.random() < 0.7 {
            k.word_stretch = r.uniform(0.6, 1.0);
        }
        k.word_jitter = r.uniform(0.03, 0.15);
        k
    }
}

/// Keying envelope at FS (raised-cosine edges) and the sample where each word ends.
pub fn envelope(r: &mut Rng, text: &str, k: &Keying) -> (Vec<f32>, Vec<usize>) {
    let dit = 1.2 / k.wpm;
    let mut segs: Vec<(f32, f64)> = vec![];
    let mut ends = vec![];
    let mut t = 0.0;
    let mut add = |segs: &mut Vec<(f32, f64)>, r: &mut Rng, lv: f32, d: f64| {
        let d = (d * (1.0 + k.jitter * r.normal())).max(0.3 * dit);
        segs.push((lv, d));
        t += d;
        t
    };
    for (wi, w) in text.split_whitespace().enumerate() {
        if wi > 0 {
            let j = (1.0 + k.word_jitter * r.normal()).max(0.5);
            add(&mut segs, r, 0.0, 7.0 * dit * k.word_stretch * j);
        }
        let mut tt = 0.0;
        for (ci, c) in w.chars().enumerate() {
            let Some((_, code)) = MORSE.iter().find(|(m, _)| *m == c) else { continue };
            if ci > 0 {
                add(&mut segs, r, 0.0, 3.0 * dit);
            }
            for (si, s) in code.chars().enumerate() {
                if si > 0 {
                    add(&mut segs, r, 0.0, dit);
                }
                tt = add(&mut segs, r, 1.0, if s == '.' { dit } else { k.dah * dit });
            }
        }
        ends.push(tt);
    }
    let mut env: Vec<f32> = vec![];
    for (lv, d) in segs {
        env.extend(std::iter::repeat_n(lv, (d * FS as f64).round() as usize));
    }
    // smooth with a Hann kernel of 2·rise+1 taps
    let rise = ((k.rise_ms * 1e-3 * FS as f64) as usize).max(1);
    let ker: Vec<f32> = (0..2 * rise + 1).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / (2 * rise) as f64).cos()) as f32).collect();
    let ks: f32 = ker.iter().sum();
    let n = env.len();
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let mut a = 0.0;
        for (j, kv) in ker.iter().enumerate() {
            let x = i as i64 + j as i64 - rise as i64;
            if x >= 0 && (x as usize) < n {
                a += env[x as usize] * kv;
            }
        }
        out[i] = a / ks;
    }
    (out, ends.into_iter().map(|e| (e * FS as f64).round() as usize).collect())
}

// ------------------------------------------------------------------ fading
/// Rayleigh fading as a sum of eight sinusoids at Doppler fd·cos(α) (Jakes-like); unit power.
#[derive(Clone)]
struct Fading {
    w: [(f64, f64); 8],
}

impl Fading {
    fn new(r: &mut Rng, fd: f64) -> Self {
        let mut w = [(0.0, 0.0); 8];
        for x in w.iter_mut() {
            *x = (2.0 * PI * fd * (2.0 * PI * r.random()).cos(), 2.0 * PI * r.random());
        }
        Self { w }
    }
    fn gain(&self, t: f64) -> (f64, f64) {
        let (mut re, mut im) = (0.0, 0.0);
        for (w, p) in self.w {
            re += (w * t + p).cos();
            im += (w * t + p).sin();
        }
        let s = (self.w.len() as f64).sqrt();
        (re / s, im / s)
    }
}

// ------------------------------------------------------------------ world
pub struct Caller {
    pub call: String,
    pub f: f64,
    pub snr: f64,
    kp: Keying,
    fade: Option<Fading>,
    phase: f64,
    leave: f64,
    worked: bool,
}

/// A transmission on the air (`who` empty: us).
pub struct Tx {
    pub who: String,
    pub text: String,
    pub t0: f64,
    pub t1: f64,
    pub f: f64,
    pub snr: f64,
    pub wpm: f64,
    /// absolute end time of each word
    pub word_ends: Vec<f64>,
    seen: usize,
    i0: usize,
    env: Vec<f32>,
    amp: f64,
    phase: f64,
    fade: Option<Fading>,
}

pub struct World {
    r: Rng,
    pub my: String,
    rate: f64,
    max_callers: usize,
    pub pool: Vec<Caller>,
    pub txs: VecDeque<Tx>,
    seen: HashSet<String>,
    next_arrival: f64,
    last_cycle: Vec<(f64, String)>,
    pos: usize,
}

impl World {
    pub fn new(seed: u64, my: &str, rate: f64, backlog: usize, max_callers: usize) -> Self {
        let mut w = Self {
            r: Rng::new(seed),
            my: my.into(),
            rate,
            max_callers,
            pool: vec![],
            txs: Default::default(),
            seen: Default::default(),
            next_arrival: 0.0,
            last_cycle: vec![],
            pos: 0,
        };
        for _ in 0..backlog {
            let c = w.new_caller(0.0);
            w.pool.push(c);
        }
        w.next_arrival = w.r.exponential(60.0 / rate.max(1e-3));
        w
    }

    fn new_caller(&mut self, t: f64) -> Caller {
        let call = loop {
            let c = callsign(&mut self.r);
            if !self.seen.contains(&c) && c != self.my {
                break c;
            }
        };
        self.seen.insert(call.clone());
        let r = &mut self.r;
        let u = r.random();
        let snr = if u < 0.10 { r.uniform(20.0, 32.0) } else if u < 0.30 { r.uniform(-12.0, -3.0) } else { r.uniform(-3.0, 12.0) };
        let f = PITCH + (150.0 * r.normal()).clamp(-450.0, 450.0);
        let kp = Keying::caller(r);
        let fade = if r.random() < 0.3 {
            None
        } else {
            let fd = r.uniform(0.05f64.ln(), 1.0f64.ln()).exp();
            Some(Fading::new(r, fd))
        };
        Caller { call, f, snr, kp, fade, phase: 2.0 * PI * r.random(), leave: t + r.uniform(900.0, 3600.0), worked: false }
    }

    pub fn update_pool(&mut self, t: f64) {
        while self.next_arrival <= t {
            let c = self.new_caller(self.next_arrival);
            self.pool.push(c);
            self.next_arrival += self.r.exponential(60.0 / self.rate.max(1e-3));
        }
        self.pool.retain(|c| !c.worked && c.leave > t);
    }

    fn transmit(&mut self, ci: usize, text: &str, t0: f64) {
        let c = &self.pool[ci];
        let (env, ends) = envelope(&mut self.r, text, &c.kp);
        let ps = 10f64.powf(c.snr / 10.0) * 2500.0 / (FS as f64 / 2.0);
        let i0 = (t0 * FS as f64) as usize;
        self.txs.push_back(Tx {
            who: c.call.clone(),
            text: text.into(),
            t0,
            t1: t0 + env.len() as f64 / FS as f64,
            f: c.f,
            snr: c.snr,
            wpm: c.kp.wpm,
            word_ends: ends.iter().map(|&e| t0 + e as f64 / FS as f64).collect(),
            seen: 0,
            i0,
            env,
            amp: (4.0 * ps).sqrt(),
            phase: c.phase,
            fade: c.fade.clone(),
        });
    }

    /// Callers hear us start and stop within a dit or two (by 0.2 s): calls not yet begun are
    /// dropped, calls under way are cut off (with a short fade).
    fn stop_callers(&mut self, t: f64) {
        let cut = t + 0.2;
        self.txs.retain(|x| x.who.is_empty() || x.t0 < cut);
        for x in self.txs.iter_mut().filter(|x| !x.who.is_empty() && x.t1 > cut) {
            let n = ((cut - x.t0) * FS as f64) as usize;
            let fade = (0.005 * FS as f64) as usize;
            x.env.truncate(n);
            let m = x.env.len();
            for k in 0..fade.min(m) {
                x.env[m - 1 - k] *= k as f32 / fade as f32;
            }
            x.t1 = cut;
            x.word_ends.retain(|&e| e <= cut);
        }
    }

    /// Our own transmission (heard as sidetone only).
    fn transmit_own(&mut self, text: &str, t0: f64, k: &Keying) -> f64 {
        self.stop_callers(t0);
        let (env, _) = envelope(&mut self.r, text, k);
        let t1 = t0 + env.len() as f64 / FS as f64;
        self.txs.push_back(Tx {
            who: String::new(),
            text: text.into(),
            t0,
            t1,
            f: PITCH,
            snr: 0.0,
            wpm: k.wpm,
            word_ends: vec![],
            seen: 0,
            i0: (t0 * FS as f64) as usize,
            env,
            amp: 1.0,
            phase: 0.0,
            fade: None,
        });
        t1
    }

    fn call_text(&mut self, call: &str) -> String {
        let u = self.r.random();
        if u < 0.12 {
            format!("{call} {call}")
        } else if u < 0.17 {
            format!("DE {call}")
        } else {
            call.into()
        }
    }

    /// Callers answer our TU / AGN? / partial: staggered starts, at most `max_callers`.
    fn call_round(&mut self, t_end: f64, frag: Option<&str>) {
        self.update_pool(t_end);
        let mut cand = vec![];
        for i in 0..self.pool.len() {
            let p = match frag {
                Some(f) if self.pool[i].call.contains(f) => 0.9,
                Some(_) => 0.1,
                None => 0.85,
            };
            if self.r.random() < p {
                cand.push(i);
            }
        }
        for i in (1..cand.len()).rev() {
            let j = self.r.below(i + 1);
            cand.swap(i, j);
        }
        self.last_cycle.clear();
        for &ci in cand.iter().take(self.max_callers) {
            let delay = if self.r.random() < 0.03 { self.r.uniform(2.0, 3.5) } else { self.r.uniform(0.2, 1.5) };
            let call = self.pool[ci].call.clone();
            let text = self.call_text(&call);
            self.transmit(ci, &text, t_end + delay);
            self.last_cycle.push((t_end + delay, call));
        }
    }

    /// We sent "<sent> 5NN". Returns what happened and who answered.
    fn answer(&mut self, sent: &str, t_end: f64) -> (Answer, Option<String>) {
        self.update_pool(t_end);
        let delay = self.r.uniform(0.3, 1.0);
        let replies = ["TU 5NN", "5NN TU", "R 5NN", "5NN", "R TU 5NN", "TU 5NN TU"];
        let reply = replies[self.r.below(replies.len())];
        if let Some(ci) = self.pool.iter().position(|c| c.call == sent) {
            self.transmit(ci, reply, t_end + delay);
            if self.pool.len() > 1 && self.r.random() < 0.3 {
                // a tail-ender
                let i = loop {
                    let i = self.r.below(self.pool.len());
                    if i != ci {
                        break i;
                    }
                };
                let call = self.pool[i].call.clone();
                let d = self.r.uniform(1.0, 3.0);
                self.transmit(i, &call, t_end + d);
            }
            return (Answer::Ok, Some(sent.into()));
        }
        let recent: HashSet<&str> = self.last_cycle.iter().map(|x| x.1.as_str()).collect();
        let near = self
            .pool
            .iter()
            .enumerate()
            .filter(|(_, c)| recent.contains(c.call.as_str()))
            .map(|(i, c)| (edit_distance(&c.call, sent), i))
            .min();
        if let Some((d, ci)) = near {
            if d <= 2 {
                let call = self.pool[ci].call.clone();
                if self.r.random() < 0.2 {
                    self.transmit(ci, reply, t_end + delay); // answers anyway: busted if logged
                    return (Answer::Bust, Some(call));
                }
                self.transmit(ci, &format!("{call} {call}"), t_end + delay);
                return (Answer::Correct, Some(call));
            }
        }
        // nobody: a few callers go again
        for _ in 0..1 + self.r.below(3) {
            if self.pool.is_empty() {
                break;
            }
            let i = self.r.below(self.pool.len());
            let call = self.pool[i].call.clone();
            let d = self.r.uniform(0.3, 1.5);
            self.transmit(i, &call, t_end + d);
        }
        (Answer::None, None)
    }

    fn mark_worked(&mut self, call: &str) {
        if let Some(c) = self.pool.iter_mut().find(|c| c.call == call) {
            c.worked = true;
        }
    }

    /// Is a caller on the air (audibly) now? What the operator hears, whatever is decoded.
    fn active(&self, t: f64) -> bool {
        self.txs.iter().any(|x| !x.who.is_empty() && x.t0 <= t && t < x.t1 && x.snr >= -12.0)
    }

    /// Stations transmitting at t.
    pub fn on_air(&self, t: f64) -> Vec<&Tx> {
        self.txs.iter().filter(|x| !x.who.is_empty() && x.t0 <= t && t < x.t1).collect()
    }

    /// Receiver audio up to t (signals + unit white noise) and our sidetone, both at FS.
    pub fn advance(&mut self, t: f64) -> (Vec<f32>, Vec<f32>) {
        let i1 = (t * FS as f64) as usize;
        if i1 <= self.pos {
            return (vec![], vec![]);
        }
        let n = i1 - self.pos;
        let mut rx: Vec<f32> = (0..n).map(|_| self.r.normal() as f32).collect();
        let mut side = vec![0.0f32; n];
        for tx in &self.txs {
            let a = tx.i0.max(self.pos);
            let b = (tx.i0 + tx.env.len()).min(i1);
            for i in a..b {
                let e = tx.env[i - tx.i0] as f64;
                if e == 0.0 {
                    continue;
                }
                let tt = i as f64 / FS as f64;
                let ph = 2.0 * PI * tx.f * tt + tx.phase;
                if tx.who.is_empty() {
                    side[i - self.pos] += (e * ph.sin()) as f32;
                    continue;
                }
                let v = match &tx.fade {
                    Some(fd) => {
                        let (gr, gi) = fd.gain(tt);
                        gr * ph.cos() - gi * ph.sin()
                    }
                    None => ph.cos(),
                };
                rx[i - self.pos] += (tx.amp * e * v) as f32;
            }
        }
        self.pos = i1;
        let keep = t - 60.0;
        while self.txs.front().is_some_and(|x| x.t1 < keep) {
            self.txs.pop_front();
        }
        (rx, side)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Answer {
    Ok,
    Bust,
    Correct,
    None,
}

pub fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + (a[i - 1] != b[j - 1]) as usize);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// A complete callsign: prefix (1-3 characters, at least one letter unless it starts with a
/// digit and a letter, e.g. 7L), area digit, 1-4 letter suffix, optional /P, /M, /QRP, /7.
/// A copy with its prefix missing ("2XZ", "0TI") is a fragment, not a call.
fn is_call(w: &str, my: &str) -> bool {
    if w == my || EXCH.contains(&w) {
        return false;
    }
    let (base, suf) = match w.split_once('/') {
        Some((b, s)) => (b, Some(s)),
        None => (w, None),
    };
    if let Some(s) = suf {
        if s.is_empty() || s.len() > 3 || !s.chars().all(|c| c.is_ascii_alphanumeric()) {
            return false;
        }
    }
    let c: Vec<char> = base.chars().collect();
    // the area digit: the last digit, followed by the suffix letters only
    let Some(d) = c.iter().rposition(|x| x.is_ascii_digit()) else { return false };
    let (pre, tail) = (&c[..d], &c[d + 1..]);
    (1..=3).contains(&pre.len())
        && pre.iter().all(|x| x.is_ascii_uppercase() || x.is_ascii_digit())
        && pre.iter().any(|x| x.is_ascii_uppercase())
        && (1..=4).contains(&tail.len())
        && tail.iter().all(|x| x.is_ascii_uppercase())
}

/// "DEJA1ABC" (DE run into the call) -> "JA1ABC".
fn strip_de(w: &str, my: &str) -> String {
    match w.strip_prefix("DE") {
        Some(rest) if is_call(rest, my) => rest.to_string(),
        _ => w.to_string(),
    }
}

fn is_fragment(w: &str, my: &str) -> bool {
    w.len() >= 3 && w != my && !EXCH.contains(&w) && !["AGN", "DE", "QRZ"].contains(&w)
}

// ------------------------------------------------------------------ decoded words
#[derive(Debug, Clone)]
pub struct Token {
    pub text: String,
    pub t_first: f64,
    pub t_end: f64,
    pub conf: f32,
    pub f: f64,
    pub level: f64,
}

#[derive(Default)]
struct Assembler {
    cur: Vec<(String, f64, f32)>,
    last_t: f64,
}

/// A word ends after this much decoded audio with no character (as qsosim): shorter cuts the
/// last letter off slow callers (B at 15 wpm follows the previous letter by ~1 s).
const WORD_GAP: f64 = 1.5;

/// Words from every channel's character stream: a word ends at a decoded space or after
/// WORD_GAP of decoded audio with nothing more; its confidence is its least sure character.
fn collect_tokens(e: &mut Engine, asm: &mut HashMap<u64, Assembler>) -> Vec<Token> {
    let mut out = vec![];
    for ch in e.channels.iter_mut() {
        let ev = ch.dec.events.as_mut().map(std::mem::take).unwrap_or_default();
        let a = asm.entry(ch.id).or_default();
        let flush = |a: &mut Assembler, out: &mut Vec<Token>| {
            if a.cur.is_empty() {
                return;
            }
            let text: String = a.cur.iter().map(|x| x.0.as_str()).collect();
            let (t0, t1) = (a.cur[0].1, a.cur[a.cur.len() - 1].1);
            let conf = a.cur.iter().map(|x| x.2).fold(1.0, f32::min);
            a.cur.clear();
            out.push(Token { text: strip_de(&text, ""), t_first: t0, t_end: t1, conf, f: ch.f, level: ch.level_between(t0, t1) });
        };
        for c in ev {
            let t = ch.frame_time(c.frame);
            if c.ch == " " {
                flush(a, &mut out);
            } else {
                a.cur.push((c.ch, t, c.prob));
                a.last_t = t;
            }
        }
        let horizon = ch.frame_time(ch.dec.frames_out);
        if !a.cur.is_empty() && horizon - a.last_t > WORD_GAP {
            flush(a, &mut out);
        }
    }
    asm.retain(|id, _| e.channels.iter().any(|c| c.id == *id));
    out
}

/// Words still being assembled (what the screen shows of a word not yet ended).
fn pending_tokens(e: &Engine, asm: &HashMap<u64, Assembler>) -> Vec<Token> {
    e.channels
        .iter()
        .filter_map(|ch| {
            let a = asm.get(&ch.id)?;
            if a.cur.is_empty() {
                return None;
            }
            let text: String = a.cur.iter().map(|x| x.0.as_str()).collect();
            let (t0, t1) = (a.cur[0].1, a.cur[a.cur.len() - 1].1);
            let conf = a.cur.iter().map(|x| x.2).fold(1.0, f32::min);
            Some(Token { text: strip_de(&text, ""), t_first: t0, t_end: t1, conf, f: ch.f, level: ch.level_between(t0, t1) })
        })
        .collect()
}

// ------------------------------------------------------------------ operator
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Stats {
    pub qsos: usize,
    pub busts: usize,
    pub corrections: usize,
    pub agn: usize,
    pub partials: usize,
    pub cq: usize,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Sent {
    pub t: f64,
    pub t1: f64,
    pub text: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Qso {
    pub t: f64,
    pub call: String,
    /// the station logged is the one that answered (false: busted)
    pub ok: bool,
    pub f: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Idle,
    Calls,
    Exchange,
}

pub struct Operator {
    pub my: String,
    pub keying: Keying,
    theta: f32,
    strong_db: f64,
    react: f64,
    pub latency: f64,
    pub stats: Stats,
    pub state: State,
    tokens: Vec<Token>,
    pub tx_end: f64,
    listen_from: f64,
    last_arrival: f64,
    last_act: f64,
    pub sent: String,
    lock_f: Option<f64>,
    retries: usize,
    answering: Option<String>,
    answer_kind: Answer,
    pub sends: Vec<Sent>,
    pub log: Vec<Qso>,
    since_id: usize,
    id_every: usize,
    /// words on screen not yet ended; read once the caller has stopped (by ear)
    pending: Vec<Token>,
}

impl Operator {
    pub fn new(my: &str, wpm: f64) -> Self {
        Self {
            my: my.into(),
            keying: Keying::exact(wpm),
            theta: 0.9,
            strong_db: 15.0,
            react: 0.3,
            latency: 1.0,
            stats: Stats::default(),
            state: State::Idle,
            tokens: vec![],
            tx_end: 0.0,
            listen_from: 0.0,
            last_arrival: -1e9,
            last_act: -1e9,
            sent: String::new(),
            lock_f: None,
            retries: 0,
            answering: None,
            answer_kind: Answer::None,
            sends: vec![],
            log: vec![],
            since_id: 0,
            id_every: 4,
            pending: vec![],
        }
    }

    fn send(&mut self, w: &mut World, text: &str, t: f64) -> f64 {
        let t0 = t + self.react;
        self.tx_end = w.transmit_own(text, t0, &self.keying);
        self.sends.push(Sent { t: t0, t1: self.tx_end, text: text.into() });
        if self.sends.len() > 200 {
            self.sends.drain(..100);
        }
        self.listen_from = self.tx_end;
        self.tokens.clear();
        self.last_arrival = -1e9;
        self.tx_end
    }

    fn step(&mut self, w: &mut World, t: f64, new: Vec<Token>) {
        if t < self.tx_end {
            return;
        }
        let fresh: Vec<Token> = new.into_iter().filter(|k| k.t_end >= self.listen_from - 0.2).collect();
        if !fresh.is_empty() {
            self.tokens.extend(fresh);
            self.last_arrival = t;
        }
        if w.active(t) {
            self.last_act = t;
        }
        match self.state {
            State::Idle => {
                w.update_pool(t);
                if !w.pool.is_empty() {
                    self.cq(w, t);
                }
            }
            State::Calls => self.decide_call(w, t),
            State::Exchange => self.decide_exchange(w, t),
        }
    }

    fn cq(&mut self, w: &mut World, t: f64) {
        self.stats.cq += 1;
        let end = self.send(w, &format!("CQ {}", self.my), t);
        w.call_round(end, None);
        self.state = State::Calls;
    }

    /// None: nobody came on within 2 s. Some(true): the burst is over and the decoder has
    /// caught up. Some(false): still listening.
    fn burst_over(&self, t: f64) -> Option<bool> {
        if self.last_act < self.listen_from {
            return if t - self.listen_from >= 2.0 { None } else { Some(false) };
        }
        Some(t - self.last_act >= 0.3 + self.latency)
    }

    /// Words heard since our transmission; with `all`, also those not yet ended.
    fn heard_words(&self, all: bool) -> Vec<&Token> {
        let extra = self.pending.iter().filter(|k| all && k.t_end >= self.listen_from - 0.2);
        self.tokens.iter().chain(extra).collect()
    }

    fn calls(&self, all: bool) -> Vec<Token> {
        let mut best: HashMap<&str, &Token> = HashMap::new();
        for k in self.heard_words(all).into_iter().filter(|k| is_call(&k.text, &self.my)) {
            let b = best.entry(&k.text).or_insert(k);
            if k.conf > b.conf {
                *b = k;
            }
        }
        best.into_values().filter(|k| k.conf >= self.theta).cloned().collect()
    }

    fn decide_call(&mut self, w: &mut World, t: f64) {
        let Some(over) = self.burst_over(t) else {
            self.cq(w, t);
            return;
        };
        let calls = self.calls(over);
        // a call fully copied is answered at once (the decoder has already shown the whole word);
        // otherwise wait for the burst to end before a partial call or AGN?
        if !over && calls.is_empty() {
            return;
        }
        if !calls.is_empty() {
            let pick = self.choose(&calls);
            self.sent = pick.text.clone();
            self.lock_f = Some(pick.f);
            self.retries = 0;
            let end = self.send(w, &format!("{} 5NN", pick.text), t);
            (self.answer_kind, self.answering) = w.answer(&pick.text, end);
            self.state = State::Exchange;
            return;
        }
        if let Some(frag) = self.fragment(over) {
            self.stats.partials += 1;
            let end = self.send(w, &format!("{frag}?"), t);
            w.call_round(end, Some(&frag));
        } else {
            self.stats.agn += 1;
            let end = self.send(w, "AGN?", t);
            w.call_round(end, None);
        }
    }

    fn fragment(&self, all: bool) -> Option<String> {
        let mut f: Vec<&Token> = self.heard_words(all).into_iter().filter(|k| is_fragment(&k.text, &self.my) && k.conf >= self.theta).collect();
        f.sort_by(|a, b| b.text.len().cmp(&a.text.len()).then(a.t_first.total_cmp(&b.t_first)));
        f.first().map(|k| k.text.chars().take(4).collect())
    }

    fn choose(&self, calls: &[Token]) -> Token {
        let mut lv: Vec<f64> = calls.iter().map(|k| k.level).collect();
        lv.sort_by(|a, b| b.total_cmp(a));
        if lv.len() > 1 && lv[0] - lv[1] >= self.strong_db {
            return calls.iter().max_by(|a, b| a.level.total_cmp(&b.level)).unwrap().clone();
        }
        calls.iter().min_by(|a, b| a.t_first.total_cmp(&b.t_first).then(b.conf.total_cmp(&a.conf))).unwrap().clone()
    }

    fn decide_exchange(&mut self, w: &mut World, t: f64) {
        let over = self.burst_over(t);
        let heard: Vec<&Token> =
            self.heard_words(over == Some(true)).into_iter().filter(|k| self.lock_f.is_none_or(|f| (k.f - f).abs() <= 75.0)).collect();
        let corr: Option<String> = heard
            .iter()
            .find(|k| is_call(&k.text, &self.my) && k.text != self.sent && edit_distance(&k.text, &self.sent) <= 2 && k.conf >= self.theta)
            .map(|k| k.text.clone());
        let got_exch = heard.iter().any(|k| EXCH.contains(&k.text.as_str()));
        if over != Some(true) && !(got_exch && t - self.last_arrival >= 0.3) {
            if over.is_none() {
                self.retry(w, t);
            }
            return;
        }
        if let Some(c) = corr {
            self.stats.corrections += 1;
            self.sent = c;
            let end = self.send(w, &format!("{} 5NN", self.sent), t);
            (self.answer_kind, self.answering) = w.answer(&self.sent.clone(), end);
            return;
        }
        if got_exch {
            let ok = self.answering.as_deref() == Some(self.sent.as_str()) && self.answer_kind == Answer::Ok;
            if let Some(a) = self.answering.clone() {
                w.mark_worked(&a);
            }
            if ok {
                self.stats.qsos += 1;
            } else {
                self.stats.busts += 1;
            }
            self.log.push(Qso { t, call: self.sent.clone(), ok, f: self.lock_f.unwrap_or(PITCH) });
            self.since_id += 1;
            let msg = if self.since_id >= self.id_every {
                self.since_id = 0;
                self.id_every = 3 + (t * 7.0) as usize % 3; // 3-5, varied without another RNG
                format!("TU {}", self.my)
            } else {
                "TU".to_string()
            };
            let end = self.send(w, &msg, t);
            w.call_round(end, None);
            self.state = State::Calls;
            return;
        }
        self.retry(w, t);
    }

    fn retry(&mut self, w: &mut World, t: f64) {
        if self.retries < 1 {
            self.retries += 1;
            let end = self.send(w, &format!("{} 5NN", self.sent), t);
            (self.answer_kind, self.answering) = w.answer(&self.sent.clone(), end);
        } else {
            self.stats.agn += 1;
            let end = self.send(w, "AGN?", t);
            w.call_round(end, None);
            self.state = State::Calls;
        }
    }
}

// ------------------------------------------------------------------ the demo
pub struct Demo {
    pub world: World,
    pub op: Operator,
    asm: HashMap<u64, Assembler>,
    t: f64,
}

impl Demo {
    /// `rate`: new callers a minute; `backlog`: stations already waiting at the first CQ.
    /// `wpm`: our own speed (qsosim: 25).
    pub fn new(seed: u64, my: &str, wpm: f64, rate: f64, backlog: usize, max_callers: usize) -> Self {
        Self { world: World::new(seed, my, rate, backlog, max_callers), op: Operator::new(my, wpm), asm: HashMap::new(), t: 0.0 }
    }

    /// Advance 0.1 s: returns the receiver audio (feed it to the engine, then call `listen`)
    /// and our sidetone.
    pub fn audio(&mut self) -> (Vec<f32>, Vec<f32>) {
        self.t = ((self.t + 0.1) * 10.0).round() / 10.0;
        self.world.advance(self.t)
    }

    /// The operator reads what the engine decoded and acts.
    /// Perfect copy: every word 0.3 s after it ends (the protocol's upper bound).
    pub fn listen_oracle(&mut self) {
        self.op.latency = 0.3;
        let t = self.t;
        let mut toks = vec![];
        for tx in self.world.txs.iter_mut().filter(|x| !x.who.is_empty()) {
            let words: Vec<&str> = tx.text.split_whitespace().collect();
            while tx.seen < tx.word_ends.len() && tx.word_ends[tx.seen] + 0.3 <= t {
                toks.push(Token { text: words[tx.seen].into(), t_first: tx.t0, t_end: tx.word_ends[tx.seen], conf: 1.0, f: tx.f, level: tx.snr });
                tx.seen += 1;
            }
        }
        self.op.step(&mut self.world, t, toks);
    }

    pub fn listen(&mut self, e: &mut Engine) -> Result<(), crate::decoder::Error> {
        e.record_events = true;
        // our transmission just ended: fresh decoders for the calls that follow
        if self.op.tx_end > self.t - 0.1 && self.op.tx_end <= self.t {
            e.reset_decoders()?;
        }
        let toks = collect_tokens(e, &mut self.asm);
        self.op.pending = pending_tokens(e, &self.asm);
        self.op.step(&mut self.world, self.t, toks);
        Ok(())
    }

    pub fn t(&self) -> f64 {
        self.t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_and_fragments() {
        assert!(is_call("JA1ABC", "XX9DX"));
        assert!(is_call("7L2GQD/P", "XX9DX"));
        assert!(!is_call("5NN", "XX9DX"));
        assert!(!is_call("XX9DX", "XX9DX"));
        assert!(!is_call("TEST", "XX9DX"));
        assert!(!is_call("2XZ", "XX9DX"));
        assert!(!is_call("0TI", "XX9DX"));
        assert!(is_call("KH60AB", "XX9DX"));
        assert!(is_call("W1AW", "XX9DX"));
        assert!(is_call("JA1ABC/3", "XX9DX"));
        assert!(!is_call("DEJA1HQR", "XX9DX"));
        assert_eq!(strip_de("DEJA1HQR", ""), "JA1HQR");
        assert!(is_fragment("JA1", "XX9DX"));
        assert_eq!(edit_distance("JA1ABC", "JA1ABD"), 1);
    }

    #[test]
    fn envelope_timing() {
        // PARIS at 20 wpm is 50 dits minus the trailing 7-dit word gap = 43 dits = 2.58 s
        let mut r = Rng::new(1);
        let (env, ends) = envelope(&mut r, "PARIS", &Keying::exact(20.0));
        let s = env.len() as f64 / FS as f64;
        assert!((s - 2.58).abs() < 0.01, "{s}");
        assert_eq!(ends.len(), 1);
    }
}
