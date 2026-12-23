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

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::f64::consts::PI;

use crate::contest::{self, Contest};
use crate::engine::Engine;
use crate::FS;

pub const PITCH: f64 = 700.0;

/// Where callers' pitches fall. Most call on our frequency (zero beat, `on_sd` off); skilled
/// operators call off it on purpose, anywhere within `span` of `center` (user, 2026-12-13).
#[derive(Debug, Clone, Copy)]
pub struct Pitch {
    /// our pitch: where zero-beat callers are heard
    pub center: f64,
    pub span: f64,
    /// share of callers on our frequency
    pub on_frac: f64,
    pub on_sd: f64,
    /// the old model instead: normal around `center`, sd 150 Hz, cut at ±450 Hz
    pub legacy: bool,
}

impl Pitch {
    /// A pileup worked by the skimmer: ±650 Hz around 850 Hz, all the band the engine hears
    /// (FS 3200 by design: up to 1550 Hz; the user would pick from ±1000 Hz on the air).
    pub fn pileup() -> Self {
        Self { center: 850.0, span: 650.0, on_frac: 0.7, on_sd: 30.0, legacy: false }
    }
    /// A single-station receiver: the 500 Hz crystal filter passes ±250 Hz.
    pub fn single() -> Self {
        Self { center: 700.0, span: 250.0, on_frac: 0.7, on_sd: 30.0, legacy: false }
    }
    pub fn legacy() -> Self {
        Self { center: PITCH, span: 450.0, on_frac: 0.0, on_sd: 0.0, legacy: true }
    }
    /// The band the skimmer should listen to.
    pub fn band(&self) -> (f64, f64) {
        ((self.center - self.span - 60.0).max(150.0), (self.center + self.span + 60.0).min(1550.0))
    }
    fn draw(&self, r: &mut Rng) -> f64 {
        if self.legacy {
            return self.center + (150.0 * r.normal()).clamp(-450.0, 450.0);
        }
        let d = if r.random() < self.on_frac { (self.on_sd * r.normal()).clamp(-self.span, self.span) } else { r.uniform(-self.span, self.span) };
        self.center + d
    }
}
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
/// A signal report, the part of the exchange a QSO needs.
const REPORT: &[&str] = &["5NN", "599"];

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

/// Real callsigns: JTDX's ALLCALL7.TXT ("CALL," a line, "//" comments), keeping only calls
/// made of Morse characters. Not shipped with the program (it is JTDX's data): see
/// `find_allcall7`.
pub fn load_callsigns(path: impl AsRef<std::path::Path>) -> std::io::Result<Vec<String>> {
    let text = std::fs::read_to_string(path)?;
    Ok(text
        .lines()
        .map(|l| l.trim().trim_end_matches(',').to_ascii_uppercase())
        .filter(|c| !c.is_empty() && !c.starts_with("//") && c.chars().all(|ch| MORSE.iter().any(|(m, _)| *m == ch)))
        .collect())
}

/// Where ALLCALL7.TXT usually is: $JTDX_ALLCALL7, else a JTDX install
/// (C:\JTDX64\<version>\share\jtdx, C:\JTDX\..., Program Files, /usr/share/jtdx).
pub fn find_allcall7() -> Option<std::path::PathBuf> {
    use std::path::PathBuf;
    if let Some(p) = std::env::var_os("JTDX_ALLCALL7").map(PathBuf::from).filter(|p| p.is_file()) {
        return Some(p);
    }
    let mut roots: Vec<PathBuf> = vec!["C:\\JTDX64".into(), "C:\\JTDX".into()];
    for pf in ["ProgramFiles", "ProgramFiles(x86)"] {
        if let Some(d) = std::env::var_os(pf) {
            roots.push(PathBuf::from(&d).join("JTDX64"));
            roots.push(PathBuf::from(&d).join("JTDX"));
        }
    }
    let mut found = vec![];
    for root in &roots {
        // <root>\share\jtdx or <root>\<version>\share\jtdx
        let mut dirs = vec![root.clone()];
        if let Ok(rd) = std::fs::read_dir(root) {
            dirs.extend(rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()));
        }
        for d in dirs {
            let f = d.join("share").join("jtdx").join("ALLCALL7.TXT");
            if f.is_file() {
                found.push(f);
            }
        }
    }
    for f in ["/usr/share/jtdx/ALLCALL7.TXT", "/usr/local/share/jtdx/ALLCALL7.TXT"] {
        let f = PathBuf::from(f);
        if f.is_file() {
            found.push(f);
        }
    }
    // the newest file if there are several versions
    found.into_iter().max_by_key(|f| std::fs::metadata(f).and_then(|m| m.modified()).ok())
}

/// A callsign: from the real-callsign list (90 %) if there is one, else made up.
pub fn callsign_from(r: &mut Rng, list: &[String]) -> String {
    if !list.is_empty() && r.random() < 0.9 {
        return list[r.below(list.len())].clone();
    }
    callsign(r)
}

/// A made-up callsign: a common prefix, a digit, 1-3 letters, now and then /P, /M, /QRP, /n.
pub fn callsign(r: &mut Rng) -> String {
    let mut c = r.pick(PREFIXES).to_string();
    c += &r.below(10).to_string();
    for _ in 0..1 + r.below(3) {
        c.push((b'A' + r.below(26) as u8) as char);
    }
    // a JA one: a call that has been issued, drawn from this one alone (no other draw moves)
    if c.starts_with('J') || c.starts_with("7K") || c.starts_with("7L") {
        let seed = c.bytes().fold(0u64, |h, b| h.wrapping_mul(131).wrapping_add(b as u64));
        c = contest::ja_call(&mut Rng::new(seed)).0;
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
    pub fn caller(r: &mut Rng) -> Self {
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
pub(crate) struct Fading {
    w: [(f64, f64); 8],
    /// Doppler spread, Hz (over 3 Hz: auroral flutter)
    fd: f64,
}

impl Fading {
    pub(crate) fn new(r: &mut Rng, fd: f64) -> Self {
        let mut w = [(0.0, 0.0); 8];
        for x in w.iter_mut() {
            *x = (2.0 * PI * fd * (2.0 * PI * r.random()).cos(), 2.0 * PI * r.random());
        }
        Self { w, fd }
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

// ------------------------------------------------------------------ a human's ear
/// A human operator's copy, character by character (the oracle with a human's limits;
/// DISTILLCW_HUMAN="T,SEP,CAP,MISS"):
/// - weak: a character is copied with probability 1/(1+exp(-(L-T')/1.5)), L its SNR in dB
///   (2500 Hz) with the fading over it, T' = T + 10·log10(wpm/20) (a faster character has
///   less energy);
/// - overlap: lost when another caller keys over it (a quarter of its length or more) within
///   SEP Hz and no more than CAP dB under it (no beat note to tell them apart);
/// - misread: a copied character is read as its neighbour (one element changed or dropped)
///   with probability MISS·(1-p).
/// A word with a character lost keeps what came before it, marked '~' (a partial call:
/// "JA1~" is sent as "JA1?"); with fewer than two characters before the loss it is lost.
/// The draws are seeded by the transmission and the word, so the world's own draws (and so
/// the callers) are those of the plain oracle.
#[derive(Clone, Copy, Debug)]
pub struct Human {
    pub t: f64,
    pub sep: f64,
    pub cap: f64,
    pub miss: f64,
    /// a fluttery signal (Doppler over 3 Hz) needs this much more, dB: its elements smear
    /// into a buzz the ear cannot time (optional 5th value; default 6)
    pub flutter: f64,
}

impl Human {
    pub(crate) fn parse(v: &str) -> Option<Self> {
        let x: Vec<f64> = v.split(',').map(|s| s.trim().parse().ok()).collect::<Option<_>>()?;
        (x.len() == 4 || x.len() == 5).then(|| Self { t: x[0], sep: x[1], cap: x[2], miss: x[3], flutter: x.get(4).copied().unwrap_or(6.0) })
    }
}

/// One element changed (dit <-> dah) or dropped: the letters a misread gives.
fn neighbours(c: char) -> Vec<char> {
    let Some((_, code)) = MORSE.iter().find(|(m, _)| *m == c) else { return vec![] };
    let mut out = vec![];
    for i in 0..code.len() {
        let flip: String = code.chars().enumerate().map(|(j, e)| if j == i { if e == '.' { '-' } else { '.' } } else { e }).collect();
        let drop: String = code.chars().enumerate().filter(|&(j, _)| j != i).map(|(_, e)| e).collect();
        for s in [flip, drop] {
            if let Some((m, _)) = MORSE.iter().find(|(_, k)| *k == s) {
                if m.is_ascii_alphanumeric() && !out.contains(m) {
                    out.push(*m);
                }
            }
        }
    }
    out
}

impl Tx {
    /// Mean keying envelope over [a, b] s.
    fn on_frac(&self, a: f64, b: f64) -> f64 {
        let i = |t: f64| ((t * FS as f64) as i64 - self.i0 as i64).clamp(0, self.env.len() as i64) as usize;
        let (ia, ib) = (i(a), i(b));
        if ib <= ia {
            return 0.0;
        }
        self.env[ia..ib].iter().step_by(8).map(|&e| e as f64).sum::<f64>() / ((ib - ia).div_ceil(8)) as f64
    }

    /// SNR over [a, b] s with the fading: dB.
    fn level(&self, a: f64, b: f64) -> f64 {
        let g = match &self.fade {
            Some(fd) => {
                let p: f64 = (0..5).map(|k| a + (b - a) * (k as f64 + 0.5) / 5.0).map(|t| {
                    let (r, i) = fd.gain(t);
                    r * r + i * i
                }).sum::<f64>() / 5.0;
                10.0 * p.max(1e-6).log10()
            }
            None => 0.0,
        };
        self.snr + g
    }

    /// The characters of the word ending at `w1` as (start, end) times: on-runs of the keying
    /// envelope, a gap of two dits or more between characters.
    fn char_spans(&self, w0: f64, w1: f64) -> Vec<(f64, f64)> {
        let dit = 1.2 / self.wpm;
        let i = |t: f64| ((t * FS as f64) as i64 - self.i0 as i64).clamp(0, self.env.len() as i64) as usize;
        let (ia, ib) = (i(w0), i(w1 + 0.01));
        let mut runs: Vec<(usize, usize)> = vec![];
        let mut on: Option<usize> = None;
        for k in ia..ib {
            match (self.env[k] >= 0.5, on) {
                (true, None) => on = Some(k),
                (false, Some(s)) => {
                    runs.push((s, k));
                    on = None;
                }
                _ => {}
            }
        }
        if let Some(s) = on {
            runs.push((s, ib));
        }
        let gap = (2.0 * dit * FS as f64) as usize;
        let mut chars: Vec<(usize, usize)> = vec![];
        for r in runs {
            match chars.last_mut() {
                Some(c) if r.0 - c.1 < gap => c.1 = r.1,
                _ => chars.push(r),
            }
        }
        let t = |k: usize| (self.i0 + k) as f64 / FS as f64;
        chars.into_iter().map(|(a, b)| (t(a), t(b))).collect()
    }
}

impl World {
    /// `who`'s latest transmission begun in (after, t], as a human copies it (`Human`): each word
    /// ended by t (None: lost) with its end; the transmission's end and its dit.
    #[allow(clippy::type_complexity)]
    pub(crate) fn heard_by(&self, h: &Human, who: &str, t: f64, after: f64) -> Option<(Vec<(Option<String>, f64)>, f64, f64)> {
        let tx = self.txs.iter().rev().find(|x| x.who == who && x.t0 > after && x.t0 <= t)?;
        let words: Vec<(Option<String>, f64)> = tx
            .text
            .split_whitespace()
            .zip(&tx.word_ends)
            .filter(|(_, e)| **e <= t)
            .map(|(w, &e)| {
                let k = Token { text: w.into(), t_first: tx.t0, t_end: e, conf: 1.0, f: tx.f, level: tx.snr, ch: None, open: false };
                (self.hear(h, k).map(|k| k.text), e)
            })
            .collect();
        Some((words, tx.t1, 1.2 / tx.wpm))
    }

    /// What an ear on the pitch `f` has copied since `after`: the characters of every station
    /// within `df` Hz of it, whoever they are, each with its end, words ending in a space, in the
    /// order they ended. The characters lost (`Human`, or overlapping one of `deaf`) are missing
    /// from their word, the rest of it kept, as in the decoder's copy.
    pub(crate) fn ear_chars(&self, h: &Human, f: f64, df: f64, t: f64, after: f64, deaf: &[(f64, f64)]) -> Vec<(f64, char)> {
        let mut words: Vec<(f64, Vec<(f64, char)>)> = vec![];
        for tx in self.txs.iter().filter(|x| !x.who.is_empty() && (x.f - f).abs() <= df && x.t0 <= t && x.t1 > after) {
            for (w, &e) in tx.text.split_whitespace().zip(&tx.word_ends) {
                if e < after {
                    continue;
                }
                let k = Token { text: w.into(), t_first: tx.t0, t_end: e, conf: 1.0, f: tx.f, level: tx.snr, ch: None, open: false };
                let Some(heard) = self.hear_chars(h, &k) else { continue };
                let mut v: Vec<(f64, char)> = heard
                    .into_iter()
                    .filter(|&(_, a, b)| a >= after && b.min(e) <= t && !deaf.iter().any(|d| d.0 < b && d.1 > a))
                    .filter_map(|(c, _, b)| c.map(|c| (b.min(e), c)))
                    .collect();
                let Some(&(end, _)) = v.last() else { continue };
                // (letter by letter: a word still coming has no end yet)
                if e <= t {
                    v.push((end, ' '));
                }
                words.push((e, v));
            }
        }
        words.sort_by(|a, b| a.0.total_cmp(&b.0));
        words.into_iter().flat_map(|w| w.1).collect()
    }

    /// When an ear on the pitch `f` last heard a carrier there (within `df` Hz, and within `db`
    /// of `level`, strong enough to be heard), up to `t` and not in `deaf`; none in 8 s: None.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ear_carrier(&self, h: &Human, f: f64, df: f64, level: f64, db: f64, t: f64, deaf: &[(f64, f64)]) -> Option<f64> {
        let mut last: Option<f64> = None;
        for tx in self.txs.iter().filter(|x| !x.who.is_empty() && (x.f - f).abs() <= df && (x.snr - level).abs() <= db && x.t0 <= t && x.t1 > t - 8.0) {
            let mut x = t.min(tx.t1);
            while x > tx.t0.max(t - 8.0) && last.is_none_or(|l| x > l) {
                let a = x - 0.005;
                if tx.on_frac(a, x) >= 0.5 && !deaf.iter().any(|d| d.0 < x && d.1 > a) && tx.level(a - 0.05, x) - self.noise_db_at(x) >= h.t {
                    last = Some(x);
                    break;
                }
                x = a;
            }
        }
        last
    }

    /// What a human copies of the oracle's word `k` (see `Human`).
    fn hear(&self, h: &Human, k: Token) -> Option<Token> {
        let mut out = String::new();
        for (c, _, _) in self.hear_chars(h, &k)? {
            match c {
                Some(c) => out.push(c),
                None if out.chars().count() < 2 => return None,
                None => {
                    out.push('~');
                    break;
                }
            }
        }
        Some(Token { text: out, ..k })
    }

    /// The characters of the oracle's word `k` as a human copies them (None: lost), each with its
    /// start and end. None: not a word on the air.
    #[allow(clippy::type_complexity)]
    fn hear_chars(&self, h: &Human, k: &Token) -> Option<Vec<(Option<char>, f64, f64)>> {
        let tx = self.txs.iter().find(|x| !x.who.is_empty() && x.t0 == k.t_first && (x.f - k.f).abs() < 1e-9 && x.word_ends.contains(&k.t_end))?;
        let wi = tx.word_ends.iter().position(|&e| e == k.t_end)?;
        let w0 = if wi == 0 { tx.t0 } else { tx.word_ends[wi - 1] };
        // after a previous word, from a dit on: its last element's smoothed tail is still on
        let spans = tx.char_spans(if wi == 0 { w0 } else { w0 + 1.2 / tx.wpm }, k.t_end);
        let letters: Vec<char> = k.text.chars().collect();
        let trace = std::env::var_os("DISTILLCW_HUMAN_TRACE").is_some();
        if spans.len() != letters.len() {
            if trace {
                eprintln!("HUMAN span mismatch {:?}: {} spans", k.text, spans.len());
            }
            return Some(letters.into_iter().map(|c| (Some(c), w0, k.t_end)).collect());
        }
        let mut r = Rng::new(tx.t0.to_bits() ^ (tx.f.to_bits() << 1) ^ (wi as u64).wrapping_mul(0x2545_f491_4f6c_dd1d));
        let flutter = tx.fade.as_ref().is_some_and(|f| f.fd > 3.0);
        let thr = h.t + 10.0 * (tx.wpm / 20.0).log10() + if flutter { h.flutter } else { 0.0 };
        let mut out = vec![];
        for (&c, &(a, b)) in letters.iter().zip(&spans) {
            // against the band's noise as it is then (its level steps)
            let l = tx.level(a, b) - self.noise_db_at(0.5 * (a + b));
            let p = 1.0 / (1.0 + (-(l - thr) / 1.5).exp());
            let u = r.random();
            let masked = self.txs.iter().any(|o| {
                !o.who.is_empty() && !std::ptr::eq(o, tx) && o.t0 < b && o.t1 > a && (o.f - tx.f).abs() < h.sep && o.level(a, b) > tx.level(a, b) - h.cap && o.on_frac(a, b) >= 0.25
            });
            if trace {
                eprintln!("HUMAN {:?} {c} {:.1} dB thr {:.1} p {:.2} masked {masked}", k.text, l, thr, p);
            }
            if masked || u >= p || (h.t > -1e6 && self.crashed(a, b, tx.level(a, b), 1.2 / tx.wpm)) {
                out.push((None, a, b));
                continue;
            }
            let n = neighbours(c);
            let c = if !n.is_empty() && r.random() < h.miss * (1.0 - p) { n[r.below(n.len())] } else { c };
            out.push((Some(c), a, b));
        }
        Some(out)
    }
}

// ------------------------------------------------------------------ world
#[derive(Clone)]
pub struct Caller {
    pub call: String,
    pub f: f64,
    pub snr: f64,
    kp: Keying,
    fade: Option<Fading>,
    phase: f64,
    leave: f64,
    worked: bool,
    /// we sent its call wrong this QSO: it answers the right call with "TU" alone
    correcting: bool,
    /// contest: it answered our partial call with its call and exchange; our exchange then
    /// gets "TU" or "R" back
    gave_exch: bool,
    /// contest: the state or province it sends (empty otherwise)
    pub qth: String,
    /// its own reaction: how long after our over it starts calling, s (the same every round,
    /// within ±0.1 s), and its chance of calling again in each round (`World::sticky`)
    react: f64,
    keen: f64,
    /// in a QSO with another run station until then (contest): it does not call us meanwhile
    busy_until: f64,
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
    calls: Vec<String>,
    pub my: String,
    rate: f64,
    max_callers: usize,
    /// see `set_callers`; 0: as many as are waiting
    min_callers: usize,
    /// how many call in a round, when `min_callers` is set: its own draws
    count_r: Rng,
    pub pool: Vec<Caller>,
    pub txs: VecDeque<Tx>,
    seen: HashSet<String>,
    pub pitch: Pitch,
    /// where the strong QRM is placed around (120-230 Hz off): our pitch if None; S&P sets the
    /// runner's, so it is the same distance from him however we tuned
    pub qrm_around: Option<f64>,
    next_arrival: f64,
    last_cycle: Vec<(f64, String)>,
    pos: usize,
    /// the receiver's IF filter (band noise and stations; not our sidetone)
    iff: Option<Fir>,
    /// where the IF filter is centred: our pitch if None (`retune`)
    if_center: Option<f64>,
    hiss_r: Rng,
    /// a contest run (None: the DXpedition pileup / single demo)
    pub contest: Option<Contest>,
    /// the band beyond white noise (every demo)
    pub band: Band,
    /// band noise and the other run station: their own draws, so that the callers are the
    /// same whatever these are set to
    noise: NoiseState,
    /// which callers flutter (`Band::flutter`), and how: its own draws, as `noise`
    flutter_r: Rng,
    /// callers keep their habits (`Caller::react`, `keen`): after AGN? or a QSO the ones that
    /// called call again first, at the same moment, so an overlap repeats as on the air. Off
    /// (`DISTILLCW_SHUFFLE=1`): the callers of each round drawn afresh, with a fresh delay, as
    /// before 2026-12-22
    pub sticky: bool,
    /// the callers' habits: their own draws, so that calls, levels and pitches are the same
    habit_r: Rng,
    /// contest: stations we worked that will call us again (a dupe), and when
    returning: Vec<(f64, Caller)>,
}

/// The band as every demo hears it, beyond white noise: the noise's level steps, static
/// crashes, and callers on a polar path with flutter. Drawn from their own generators, so the
/// callers (calls, levels, pitches, speeds, timing) are the same with any of it on or off.
#[derive(Debug, Clone)]
pub struct Band {
    /// noise steps of up to ±6 dB every 10-60 s (rigsim's `noise_steps`)
    pub steps: bool,
    /// static crashes a second, 2-30 ms at 3-20 times the noise (rigsim: 0.5-4); 0: none
    pub qrn: f64,
    /// share of callers with flutter (Doppler 5-15 Hz) in the DXpedition demos; the contest
    /// has its own (`Contest::flutter`, east-coast callers)
    pub flutter: f64,
}

impl Default for Band {
    fn default() -> Self {
        Self { steps: true, qrn: 1.0, flutter: 0.1 }
    }
}

impl Band {
    /// White noise only (the demo before 2026-12-21).
    pub fn quiet() -> Self {
        Self { steps: false, qrn: 0.0, flutter: 0.0 }
    }

    /// `DISTILLCW_BAND`: "off" (white noise only), or "key=value,..." (steps, qrn, flutter) on
    /// top of the defaults.
    pub fn from_env() -> Self {
        let mut b = Self::default();
        if let Ok(v) = std::env::var("DISTILLCW_BAND") {
            if v.trim() == "off" || v.trim() == "0" {
                return Self::quiet();
            }
            for kv in v.split(',').filter(|s| !s.is_empty()) {
                let Some((k, v)) = kv.split_once('=') else { continue };
                let f = v.trim().parse::<f64>().ok();
                match k.trim() {
                    "steps" => b.steps = f.is_some_and(|x| x != 0.0),
                    "qrn" => b.qrn = f.unwrap_or(b.qrn),
                    "flutter" => b.flutter = f.unwrap_or(b.flutter),
                    _ => {}
                }
            }
        }
        b
    }
}

/// Another JA station running near us in the contest, and the W/VE station working it.
#[derive(Default)]
struct QrmRun {
    /// on until, next on, its next over
    until: f64,
    next_on: f64,
    next_tx: f64,
    call: String,
    f: f64,
    snr: f64,
    /// what comes next: 0 CQ, 1 a caller's call, 2 our report to him, 3 his report, 4 TU
    step: usize,
    /// the station answering it: call, state, pitch, level, keying
    caller: Option<(String, String, f64, f64, Keying)>,
}

/// The band's noise (`Band`) and, in the contest, other JA stations running near us.
struct NoiseState {
    r: Rng,
    /// level now and where it goes, dB; next change, s
    db: f64,
    to_db: f64,
    next_step: f64,
    /// next QRN crash, s; the end of a crash that runs past a block
    next_qrn: f64,
    qrn_tail: Vec<f32>,
    /// the other run stations near us (`Contest::qrm_n`)
    qrm: Vec<QrmRun>,
    /// the noise level of each block: (end time, dB), the last two minutes
    hist: VecDeque<(f64, f64)>,
    /// the crashes: (start, length in s, times the nominal noise), the last two minutes
    crashes: VecDeque<(f64, f64, f64)>,
}

/// A FIR with its history (the receiver's filter).
struct Fir {
    h: Vec<f64>,
    hist: VecDeque<f64>,
}

impl Fir {
    /// A band-pass of `width` Hz around `center`: Blackman-windowed sinc, 201 taps (about 90 Hz
    /// skirts, as a crystal filter's), unity gain at the centre.
    fn bandpass(center: f64, width: f64) -> Self {
        let taps = 201usize;
        let m = (taps - 1) as f64;
        let fc = width / 2.0 / FS as f64;
        let mut h: Vec<f64> = (0..taps)
            .map(|n| {
                let k = n as f64 - m / 2.0;
                let lp = if k == 0.0 { 2.0 * fc } else { (2.0 * PI * fc * k).sin() / (PI * k) };
                let w = 0.42 - 0.5 * (2.0 * PI * n as f64 / m).cos() + 0.08 * (4.0 * PI * n as f64 / m).cos();
                lp * w
            })
            .collect();
        let s: f64 = h.iter().sum();
        for (n, v) in h.iter_mut().enumerate() {
            *v = *v / s * 2.0 * (2.0 * PI * center / FS as f64 * (n as f64 - m / 2.0)).cos();
        }
        Self { hist: std::iter::repeat_n(0.0, taps).collect(), h }
    }

    fn run(&mut self, x: &mut [f32]) {
        for v in x.iter_mut() {
            self.hist.pop_front();
            self.hist.push_back(*v as f64);
            *v = self.hist.iter().zip(self.h.iter().rev()).map(|(a, b)| a * b).sum::<f64>() as f32;
        }
    }
}

impl World {
    /// `calls`: real callsigns to draw from (empty: made up).
    pub fn new(seed: u64, my: &str, rate: f64, backlog: usize, max_callers: usize, calls: Vec<String>, pitch: Pitch) -> Self {
        Self::with_contest(seed, my, rate, backlog, max_callers, calls, pitch, None)
    }

    /// The same, as a contest run (`contest`): only W/VE stations call (from `calls`, else made
    /// up), with the contest's speeds, levels, paths and band.
    #[allow(clippy::too_many_arguments)]
    pub fn with_contest(seed: u64, my: &str, rate: f64, backlog: usize, max_callers: usize, mut calls: Vec<String>, pitch: Pitch, contest: Option<Contest>) -> Self {
        if contest.is_some() {
            calls.retain(|c| contest::is_wve(c));
        }
        let mut w = Self {
            contest,
            band: Band::from_env(),
            flutter_r: Rng::new(seed ^ 0xf1_0773),
            sticky: !env_flag("DISTILLCW_SHUFFLE"),
            habit_r: Rng::new(seed ^ 0x4ab_175),
            returning: vec![],
            noise: NoiseState {
                r: Rng::new(seed ^ 0xc0_7e57),
                db: 0.0,
                to_db: 0.0,
                next_step: 0.0,
                crashes: VecDeque::new(),
                next_qrn: 0.0,
                qrn_tail: vec![],
                qrm: vec![],
                hist: VecDeque::new(),
            },
            pitch,
            qrm_around: None,
            r: Rng::new(seed),
            calls,
            my: my.into(),
            rate,
            max_callers,
            min_callers: 0,
            count_r: Rng::new(seed ^ 0xca11_e125),
            pool: vec![],
            txs: Default::default(),
            seen: Default::default(),
            next_arrival: 0.0,
            last_cycle: vec![],
            pos: 0,
            iff: None,
            if_center: None,
            hiss_r: Rng::new(seed ^ 0x5eed_0f41),
        };
        {
            let (b, n) = (&w.band, &mut w.noise);
            n.next_step = n.r.uniform(10.0, 60.0);
            n.next_qrn = if b.qrn > 0.0 { n.r.exponential(1.0 / b.qrn) } else { f64::INFINITY };
            if let Some(c) = w.contest.as_ref().filter(|c| c.qrm > 0.0) {
                for _ in 0..c.qrm_n {
                    let next_on = n.r.exponential(QRM_ON_S * (1.0 - c.qrm) / c.qrm);
                    n.qrm.push(QrmRun { until: -1.0, next_on, ..Default::default() });
                }
            }
        }
        for _ in 0..backlog {
            let c = w.new_caller(0.0);
            w.pool.push(c);
        }
        w.next_arrival = w.r.exponential(60.0 / rate.max(1e-3));
        w
    }

    fn new_caller(&mut self, t: f64) -> Caller {
        if self.contest.is_some() {
            return self.new_contest_caller(t);
        }
        let call = loop {
            let c = callsign_from(&mut self.r, &self.calls);
            if !self.seen.contains(&c) && c != self.my {
                break c;
            }
        };
        self.seen.insert(call.clone());
        let r = &mut self.r;
        let u = r.random();
        let snr = if u < 0.10 { r.uniform(20.0, 32.0) } else if u < 0.30 { r.uniform(-12.0, -3.0) } else { r.uniform(-3.0, 12.0) };
        let f = self.pitch.draw(r);
        let kp = Keying::caller(r);
        let mut fade = if r.random() < 0.3 {
            None
        } else {
            let fd = r.uniform(0.05f64.ln(), 1.0f64.ln()).exp();
            Some(Fading::new(r, fd))
        };
        let c = Caller { call, f, snr, kp, fade: None, phase: 2.0 * PI * r.random(), leave: t + r.uniform(900.0, 3600.0), worked: false, correcting: false, gave_exch: false, qth: String::new(), react: 0.0, keen: 0.0, busy_until: 0.0 };
        // a polar path: flutter instead of the slow fading (its own draws: the rest is the same)
        let fr = &mut self.flutter_r;
        if fr.random() < self.band.flutter {
            let fd = fr.uniform(5.0, 15.0);
            fade = Some(Fading::new(fr, fd));
        }
        let (react, keen) = self.habits();
        Caller { fade, react, keen, ..c }
    }

    /// A caller's habits: its reaction after our over (0.4-1.5 s, most of them quick) and
    /// its chance of calling in a round (most call every time; a few sit some out).
    fn habits(&mut self) -> (f64, f64) {
        let h = &mut self.habit_r;
        let react = CALL_MIN_S + 1.1 * h.random().powf(1.5);
        let keen = if h.random() < 0.8 { h.uniform(0.9, 1.0) } else { h.uniform(0.5, 0.9) };
        (react, keen)
    }

    /// A W/VE station in the contest: RBN's speeds and levels (`contest`), flutter on the polar
    /// path now and then; it calls for a minute or two, then tunes on.
    fn new_contest_caller(&mut self, t: f64) -> Caller {
        let c = self.contest.clone().expect("a contest");
        let call = loop {
            let c = if !self.calls.is_empty() && self.r.random() < 0.9 { self.calls[self.r.below(self.calls.len())].clone() } else { contest::wve_call(&mut self.r) };
            if !self.seen.contains(&c) && c != self.my {
                break c;
            }
        };
        self.seen.insert(call.clone());
        let r = &mut self.r;
        let qth = contest::state_of(r, &call);
        let snr = c.snr(r);
        let f = self.pitch.draw(r);
        let mut kp = Keying::caller(r);
        kp.wpm = c.wpm(r);
        let fade = if contest::east_coast(&call) && r.random() < c.flutter {
            let fd = r.uniform(5.0, 15.0);
            Some(Fading::new(r, fd))
        } else if r.random() < 0.3 {
            None
        } else {
            let fd = r.uniform(0.05f64.ln(), 1.0f64.ln()).exp();
            Some(Fading::new(r, fd))
        };
        let leave = t + r.uniform(20.0, 180.0);
        let phase = 2.0 * PI * r.random();
        let (react, keen) = self.habits();
        Caller { call, f, snr, kp, fade, phase, leave, worked: false, correcting: false, gave_exch: false, qth, react, keen, busy_until: 0.0 }
    }

    /// The band noise's level at t against the nominal, dB (the contest's steps; else 0).
    fn noise_db_at(&self, t: f64) -> f64 {
        self.noise.hist.iter().find(|x| x.0 >= t).map_or(self.noise.hist.back().map_or(0.0, |x| x.1), |x| x.1)
    }

    /// Whether a static crash hides a character sent in [a, b] at `db` (2500 Hz) with dits `dit` s
    /// long from an ear: louder than it for half a dit or more. The crash (decaying to 1/e in a
    /// quarter of its length, as the decoder hears it) as the ear's 100 Hz passes it: 12 dB under
    /// its level in our 1600 Hz, 10 ms longer (the filter's ringing).
    fn crashed(&self, a: f64, b: f64, db: f64, dit: f64) -> bool {
        let sig = (10f64.powf(db / 10.0) * 2500.0 / 1600.0).sqrt();
        self.noise.crashes.iter().filter(|c| c.0 < b && c.0 + c.1 + 0.01 > a).any(|&(t0, len, amp)| {
            let over = 0.25 * amp / sig;
            over > 1.0 && {
                let end = t0 + len / 4.0 * over.ln() + 0.01;
                end.min(b) - t0.max(a) >= 0.5 * dit
            }
        })
    }

    /// The state a caller sends (contest), by its call.
    pub fn qth_of(&self, call: &str) -> Option<&str> {
        self.pool.iter().find(|c| c.call == call).map(|c| c.qth.as_str())
    }

    pub fn update_pool(&mut self, t: f64) {
        while self.next_arrival <= t {
            let c = self.new_caller(self.next_arrival);
            self.pool.push(c);
            self.next_arrival += self.r.exponential(60.0 / self.rate.max(1e-3));
        }
        while let Some(i) = self.returning.iter().position(|r| r.0 <= t) {
            let (back, mut c) = self.returning.swap_remove(i);
            c.worked = false;
            c.correcting = false;
            c.gave_exch = false;
            c.busy_until = 0.0;
            c.leave = back + self.habit_r.uniform(20.0, 180.0);
            self.pool.push(c);
        }
        self.pool.retain(|c| !c.worked && c.leave > t);
    }

    /// This station is on the air after `t`, or about to be (it does not send twice at once).
    fn sending_after(&self, call: &str, t: f64) -> bool {
        self.txs.iter().any(|x| x.who == call && x.t1 > t)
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
        self.txs.retain(|x| x.who.is_empty() || is_qrm(&x.who) || x.t0 < cut);
        for x in self.txs.iter_mut().filter(|x| !x.who.is_empty() && !is_qrm(&x.who) && x.t1 > cut) {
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

    /// A station's transmission put on the air from outside the demo's own callers (the S&P
    /// demo's runner and the other callers; `who` starts with '#', so our transmission does not
    /// stop it): returns its end.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn put(&mut self, who: String, text: &str, t0: f64, f: f64, snr: f64, k: &Keying, fade: Option<Fading>, r: &mut Rng) -> f64 {
        let (env, ends) = envelope(r, text, k);
        let ps = 10f64.powf(snr / 10.0) * 2500.0 / (FS as f64 / 2.0);
        let t1 = t0 + env.len() as f64 / FS as f64;
        self.txs.push_back(Tx {
            who,
            text: text.into(),
            t0,
            t1,
            f,
            snr,
            wpm: k.wpm,
            word_ends: ends.iter().map(|&e| t0 + e as f64 / FS as f64).collect(),
            seen: 0,
            i0: (t0 * FS as f64) as usize,
            env,
            amp: (4.0 * ps).sqrt(),
            phase: 2.0 * PI * r.random(),
            fade,
        });
        t1
    }

    /// The rig retuned so that a station heard at audio pitch `f` is centred in the IF filter
    /// (S&P: zero-beating the runner once found); None: back to our pitch. The station's audio
    /// pitch is kept (the channel stays on it); only the filter moves, which is what matters.
    pub(crate) fn retune(&mut self, f: Option<f64>) {
        if self.if_center != f {
            self.if_center = f;
            self.iff = None;
        }
    }

    /// S&P: our VFO moved up by `dv` Hz: every station's audio pitch moves down by as much
    /// (transmissions under way too; ours, the sidetone, stays).
    pub(crate) fn shift(&mut self, dv: f64) {
        for tx in self.txs.iter_mut().filter(|x| !x.who.is_empty()) {
            tx.f -= dv;
        }
    }

    /// Our own transmission in S&P: the stations we call do not stop for it (`put`'s).
    pub(crate) fn send_own(&mut self, text: &str, t0: f64, k: &Keying) -> f64 {
        let (env, _) = envelope(&mut self.r, text, k);
        let t1 = t0 + env.len() as f64 / FS as f64;
        self.txs.push_back(Tx {
            who: String::new(),
            text: text.into(),
            t0,
            t1,
            f: self.pitch.center,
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
            f: self.pitch.center,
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

    /// Stations calling at once after our CQ, TU or AGN?: with `min` 0 as many as are waiting
    /// and care to call, `max` at most; else a number drawn from `min` to `max` each round, new
    /// ones coming when fewer are waiting.
    pub fn set_callers(&mut self, min: usize, max: usize) {
        self.max_callers = max.max(1);
        self.min_callers = min.min(self.max_callers);
    }

    /// Callers answer our TU / AGN? / partial: staggered starts, at most `max_callers`.
    fn call_round(&mut self, t_end: f64, frag: Option<&str>) {
        self.update_pool(t_end);
        let mut cand = vec![];
        // contest: a station takes a partial as its own when 2 characters or more of it agree
        // with its call
        let contest = self.contest.is_some();
        let fits = |call: &str, f: &str| call.contains(f) || (contest && partial_fits(call, f));
        for i in 0..self.pool.len() {
            if self.pool[i].busy_until > t_end {
                continue;
            }
            let p = match frag {
                Some(f) if fits(&self.pool[i].call, f) => 0.9,
                Some(_) => 0.1,
                None if self.sticky => self.pool[i].keen,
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
        if self.sticky {
            // those who called last round are on the air first: a pileup does not thin out
            // because we sent AGN?
            let last: HashSet<&str> = self.last_cycle.iter().map(|x| x.1.as_str()).collect();
            let pool = &self.pool;
            cand.sort_by_key(|&i| !last.contains(pool[i].call.as_str()));
        }
        // a partial is for one station: no least number then
        let mut most = self.max_callers;
        if self.min_callers > 0 && frag.is_none() {
            most = self.min_callers + self.count_r.below(self.max_callers - self.min_callers + 1);
            for i in 0..self.pool.len() {
                if cand.len() < most && !cand.contains(&i) && self.pool[i].busy_until <= t_end {
                    cand.push(i);
                }
            }
            while cand.len() < most {
                let c = self.new_caller(t_end);
                cand.push(self.pool.len());
                self.pool.push(c);
            }
        }
        self.last_cycle.clear();
        for &ci in cand.iter().take(most) {
            // from 0.4 s: on the IC-705 recordings of 2026-12-19 (a POTA pileup and a QSO, 42
            // overs) no one started sooner (0.2 s before; user, 2026-12-19)
            let late = self.r.random() < 0.03;
            let delay = if late {
                self.r.uniform(2.0, 3.5)
            } else if self.sticky {
                (self.pool[ci].react + self.r.uniform(-0.1, 0.1)).max(CALL_MIN_S)
            } else {
                self.r.uniform(CALL_MIN_S, 1.5)
            };
            let call = self.pool[ci].call.clone();
            let qth = self.pool[ci].qth.clone();
            // contest: a station whose call our partial fits sends its full call and its
            // exchange (user, 2026-12-21)
            let text = match frag {
                Some(f) if !qth.is_empty() && fits(&call, f) => {
                    self.pool[ci].gave_exch = true;
                    self.pool[ci].leave = self.pool[ci].leave.max(t_end + 60.0);
                    if self.r.random() < 0.3 { format!("{call} 5NN {qth} {qth}") } else { format!("{call} 5NN {qth}") }
                }
                _ => self.call_text(&call),
            };
            self.transmit(ci, &text, t_end + delay);
            self.last_cycle.push((t_end + delay, call));
        }
    }

    /// We sent "<sent> 5NN". Returns what happened and who answered.
    /// We sent "<sent> 5NN". The station whose call it is sends its report ("TU" alone when
    /// it had to correct us), now and then with its call to confirm. A station whose call it
    /// nearly is (1-2 characters off) sends its call back, with or without "DE" and the
    /// report, as often as it takes (user, 2026-12-13).
    fn answer(&mut self, sent: &str, t_end: f64) -> (Answer, Option<String>) {
        // a station that has just called and hears its call (or nearly) does not leave now
        for c in self.pool.iter_mut() {
            if edit_distance(&c.call, sent) <= 2 && self.txs.iter().any(|x| x.who == c.call && x.t1 > t_end - 15.0) {
                c.leave = c.leave.max(t_end + 20.0);
            }
        }
        self.update_pool(t_end);
        let delay = self.r.uniform(CALL_MIN_S, 1.0);
        if let Some(ci) = self.pool.iter().position(|c| c.call == sent) {
            // contest: a station we are working stays until the QSO is over
            if !self.pool[ci].qth.is_empty() {
                self.pool[ci].leave = self.pool[ci].leave.max(t_end + 60.0);
            }
            let call = self.pool[ci].call.clone();
            let qth = self.pool[ci].qth.clone();
            let reply = if !qth.is_empty() {
                // the contest: its report and state; after correcting us, "TU" or "R" with them
                if std::mem::take(&mut self.pool[ci].correcting) {
                    if self.r.random() < 0.5 { format!("TU 5NN {qth}") } else { format!("R 5NN {qth}") }
                } else if std::mem::take(&mut self.pool[ci].gave_exch) {
                    // it has sent its exchange already: it acknowledges ours
                    ["TU", "R", "R TU"][self.r.below(3)].to_string()
                } else if self.r.random() < 0.15 {
                    format!("R {call} 5NN {qth}")
                } else {
                    let replies = ["TU 5NN Q", "5NN Q", "R 5NN Q", "5NN Q Q", "TU 5NN Q TU", "599 Q"];
                    replies[self.r.below(replies.len())].replace('Q', &qth)
                }
            } else if std::mem::take(&mut self.pool[ci].correcting) {
                "TU".to_string()
            } else if self.r.random() < 0.15 {
                if self.r.random() < 0.5 { format!("R {call} 5NN") } else { format!("{call} 5NN TU") }
            } else {
                let replies = ["TU 5NN", "5NN TU", "R 5NN", "5NN", "R TU 5NN", "TU 5NN TU"];
                replies[self.r.below(replies.len())].to_string()
            };
            self.transmit(ci, &reply, t_end + delay);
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
                if !self.sending_after(&call, t_end) {
                    self.transmit(i, &call, t_end + d);
                }
            }
            return (Answer::Ok, Some(sent.into()));
        }
        let recent: HashSet<&str> = self.last_cycle.iter().map(|x| x.1.as_str()).collect();
        let near = self
            .pool
            .iter()
            .enumerate()
            .filter(|(_, c)| c.correcting || recent.contains(c.call.as_str()))
            .map(|(i, c)| (edit_distance(&c.call, sent), i))
            .min();
        if let Some((d, ci)) = near {
            if d <= 2 {
                // our call for it was 1-2 characters off: it sends its call back
                let call = self.pool[ci].call.clone();
                self.pool[ci].correcting = true;
                if !self.pool[ci].qth.is_empty() {
                    self.pool[ci].leave = self.pool[ci].leave.max(t_end + 60.0);
                }
                let u = self.r.random();
                let mut text = if u < 0.5 { call.clone() } else if u < 0.8 { format!("{call} {call}") } else { format!("DE {call}") };
                if self.r.random() < 0.5 {
                    text.push_str(" 5NN");
                    if !self.pool[ci].qth.is_empty() {
                        text = format!("{text} {}", self.pool[ci].qth);
                    }
                }
                self.transmit(ci, &text, t_end + delay);
                return (Answer::Correct, Some(call));
            }
        }
        // nobody: a few callers go again
        for _ in 0..(1 + self.r.below(3)).min(self.max_callers) {
            if self.pool.is_empty() {
                break;
            }
            let i = self.r.below(self.pool.len());
            let call = self.pool[i].call.clone();
            let d = self.r.uniform(CALL_MIN_S, 1.5);
            if !self.sending_after(&call, t_end) {
                self.transmit(i, &call, t_end + d);
            }
        }
        (Answer::None, None)
    }

    /// Contest: we asked "ST?": the station sends its state again.
    fn send_state(&mut self, call: &str, t_end: f64) {
        self.update_pool(t_end);
        let Some(ci) = self.pool.iter().position(|c| c.call == call && !c.qth.is_empty()) else { return };
        let q = self.pool[ci].qth.clone();
        let text = match self.r.below(4) {
            0 => format!("{q} {q}"),
            1 => format!("5NN {q}"),
            2 => format!("{q} {q} {q}"),
            _ => q,
        };
        let delay = self.r.uniform(CALL_MIN_S, 1.0);
        self.transmit(ci, &text, t_end + delay);
    }

    fn mark_worked(&mut self, call: &str, t: f64) {
        let dupe = self.contest.as_ref().map_or(0.0, |c| c.dupe);
        if let Some(c) = self.pool.iter_mut().find(|c| c.call == call) {
            c.worked = true;
            // a station that does not check its log calls us again later
            if dupe > 0.0 && self.habit_r.random() < dupe {
                let back = t + self.habit_r.uniform(60.0, 600.0);
                self.returning.push((back, c.clone()));
            }
        }
    }

    /// Is a caller on the air (audibly) now? What the operator hears, whatever is decoded.
    fn active(&self, t: f64) -> bool {
        self.txs.iter().any(|x| !x.who.is_empty() && !is_qrm(&x.who) && x.t0 <= t && t < x.t1 && x.snr >= -12.0)
    }

    /// Someone audible is sending within `hz` of `f`.
    fn active_near(&self, t: f64, f: f64, hz: f64) -> bool {
        self.txs.iter().any(|x| !x.who.is_empty() && !is_qrm(&x.who) && x.t0 <= t && t < x.t1 && x.snr >= -12.0 && (x.f - f).abs() <= hz)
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
        self.band_noise(&mut rx, t);
        let mut side = vec![0.0f32; n];
        // our own transmission mutes the receiver (a rig, an SDR alike) until the break-in
        // delay after it; DISTILLCW_RX_DURING_TX=1: the band is heard all along (only a remote
        // receiver would do that)
        let mut muted = vec![false; n];
        if !rx_during_tx() {
            for tx in self.txs.iter().filter(|x| x.who.is_empty()) {
                let a = tx.i0.max(self.pos);
                let b = (tx.i0 + tx.env.len() + (break_in_s() * FS as f64) as usize).min(i1);
                for m in muted.iter_mut().take(b.saturating_sub(self.pos)).skip(a.saturating_sub(self.pos)) {
                    *m = true;
                }
            }
        }
        // S&P's band: stations far out of the IF filter are not heard (nor computed); FS is
        // 3200 Hz, so a pitch over 1600 Hz would alias back into the passband
        let fc = self.if_center.unwrap_or(self.pitch.center);
        let reach = (2.0 * self.pitch.span).max(500.0) / 2.0 + 400.0;
        for tx in self.txs.iter().filter(|x| x.who.is_empty() || (x.f - fc).abs() <= reach) {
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
        // the receiver's IF filter: as wide as the callers are spread (single: the 500 Hz
        // crystal filter, pileup: ±650 Hz); DISTILLCW_IF=HZ another width, "off": none
        let (fc, span) = (self.if_center.unwrap_or(self.pitch.center), self.pitch.span);
        if self.iff.is_none() {
            self.iff = match std::env::var("DISTILLCW_IF").ok().as_deref() {
                Some("off") => Some(Fir { h: vec![1.0], hist: [0.0].into() }),
                v => Some(Fir::bandpass(fc, v.and_then(|v| v.parse().ok()).unwrap_or((2.0 * span).max(500.0)))),
            };
        }
        if let Some(f) = self.iff.as_mut() {
            f.run(&mut rx);
        }
        // muted: the receiver's own hiss, and our sidetone at our pitch (zero beat with the
        // station we answer)
        // the audio stage's own hiss is there always (also out of the IF filter's passband);
        // muted, nothing else but our sidetone. Its own generator: the band and the callers are
        // the same whatever the receiver does.
        let (hiss, tone) = mute_levels();
        for ((v, &m), &sd) in rx.iter_mut().zip(&muted).zip(&side) {
            let h = hiss * self.hiss_r.normal() as f32;
            *v = if m { h + tone * sd } else { *v + h };
        }
        self.pos = i1;
        let keep = t - 60.0;
        while self.txs.front().is_some_and(|x| x.t1 < keep) {
            self.txs.pop_front();
        }
        (rx, side)
    }
}

/// The other run station's transmissions are marked so (not a caller of ours).
fn is_qrm(who: &str) -> bool {
    who.starts_with('#')
}

/// The other run station: on for this long on average, s.
const QRM_ON_S: f64 = 240.0;

impl World {
    /// The band (`Band`) on this block of noise ending at t: level steps, QRN crashes; in the
    /// contest also the other JA station's overs (put on the air as transmissions).
    fn band_noise(&mut self, rx: &mut [f32], t: f64) {
        let b = self.band.clone();
        let n = rx.len();
        let t0 = t - n as f64 / FS as f64;
        let nz = &mut self.noise;
        // level steps of up to ±6 dB every 10-60 s, about 0.4 s to move (rigsim's noise_steps)
        if b.steps {
            if t >= nz.next_step {
                nz.to_db = (nz.to_db + nz.r.uniform(-6.0, 6.0)).clamp(-6.0, 6.0);
                nz.next_step = t + nz.r.uniform(10.0, 60.0);
            }
            let from = nz.db;
            let step = (nz.to_db - nz.db).clamp(-1.5, 1.5);
            nz.db += step;
            nz.hist.push_back((t, nz.db));
            while nz.hist.front().is_some_and(|x| x.0 < t - 120.0) {
                nz.hist.pop_front();
            }
            for (i, v) in rx.iter_mut().enumerate() {
                let db = from + step * (i + 1) as f64 / n as f64;
                *v *= 10f64.powf(db / 20.0) as f32;
            }
        }
        // QRN: crashes of 2-30 ms, 3-20 times the noise (rigsim's qrn)
        let tail = std::mem::take(&mut nz.qrn_tail);
        for (v, a) in rx.iter_mut().zip(&tail) {
            *v += a;
        }
        if tail.len() > n {
            nz.qrn_tail = tail[n..].to_vec();
        }
        while nz.next_qrn < t {
            let i = ((nz.next_qrn - t0).max(0.0) * FS as f64) as usize;
            let len = (nz.r.uniform(0.002, 0.03) * FS as f64).max(1.0) as usize;
            let amp = nz.r.uniform(3.0, 20.0);
            nz.crashes.push_back((nz.next_qrn, len as f64 / FS as f64, amp));
            while nz.crashes.front().is_some_and(|x| x.0 < t - 120.0) {
                nz.crashes.pop_front();
            }
            for k in 0..len {
                let v = (amp * nz.r.normal() * (-(k as f64) / (len as f64 / 4.0)).exp()) as f32;
                let j = i + k;
                if j < n {
                    rx[j] += v;
                } else {
                    let m = j - n;
                    if nz.qrn_tail.len() <= m {
                        nz.qrn_tail.resize(m + 1, 0.0);
                    }
                    nz.qrn_tail[m] += v;
                }
            }
            nz.next_qrn += nz.r.exponential(1.0 / b.qrn);
        }
        let Some(c) = self.contest.clone() else { return };
        // other JA stations running near us (`qrm_around`), strong, each on and off by itself,
        // and the W/VE stations answering them
        let around = self.qrm_around.unwrap_or(self.pitch.center);
        for q in 0..nz.qrm.len() {
            if t >= nz.qrm[q].next_on && t > nz.qrm[q].until {
                let taken: Vec<f64> = nz.qrm.iter().filter(|x| x.until >= t).map(|x| x.f).collect();
                let mut f = around;
                for _ in 0..20 {
                    let side = if nz.r.random() < 0.5 { -1.0 } else { 1.0 };
                    f = around + side * nz.r.uniform(c.qrm_hz.0, c.qrm_hz.1);
                    if taken.iter().all(|&g| (g - f).abs() >= 60.0) {
                        break;
                    }
                }
                let call = contest::ja_call(&mut nz.r).0;
                let until = t + nz.r.uniform(0.5, 1.5) * QRM_ON_S;
                let next_on = until + nz.r.exponential(QRM_ON_S * (1.0 - c.qrm) / c.qrm.max(1e-6));
                let snr = nz.r.uniform(8.0, 25.0);
                nz.qrm[q] = QrmRun { until, next_on, next_tx: t, call, f, snr, step: 0, caller: None };
            }
            if !(t <= nz.qrm[q].until && t >= nz.qrm[q].next_tx) {
                continue;
            }
            let run = &mut nz.qrm[q];
            // (text, from the runner?)
            let (text, runner) = match run.step {
                0 => (format!("CQ TEST {}", run.call), true),
                1 => (run.caller.as_ref().map(|x| x.0.clone()).unwrap_or_default(), false),
                2 => (format!("{} {}", run.caller.as_ref().map(|x| x.0.as_str()).unwrap_or(""), contest::ja_exchange(&run.call)), true),
                3 => (format!("{} {}", if nz.r.random() < 0.5 { "TU 5NN" } else { "5NN" }, run.caller.as_ref().map(|x| x.1.as_str()).unwrap_or("")), false),
                _ => (if nz.r.random() < 0.5 { "TU".to_string() } else { format!("TU {}", run.call) }, true),
            };
            let (who, f, snr, k) = if runner {
                (format!("#{}", run.call), run.f, run.snr, Keying::exact(nz.r.uniform(28.0, 34.0)))
            } else {
                let x = run.caller.as_ref().expect("a caller");
                (format!("#{}", x.0), x.2, x.3, x.4.clone())
            };
            let (env, ends) = envelope(&mut nz.r, &text, &k);
            let len = env.len() as f64 / FS as f64;
            let ps = 10f64.powf(snr / 10.0) * 2500.0 / (FS as f64 / 2.0);
            self.txs.push_back(Tx {
                who,
                text,
                t0: t,
                t1: t + len,
                f,
                snr,
                wpm: k.wpm,
                word_ends: ends.iter().map(|&e| t + e as f64 / FS as f64).collect(),
                seen: 0,
                i0: (t * FS as f64) as usize,
                env,
                amp: (4.0 * ps).sqrt(),
                phase: 0.0,
                fade: None,
            });
            let run = &mut nz.qrm[q];
            run.step = match run.step {
                // a CQ: answered (a W/VE station near its pitch), or the next CQ after a gap
                0 if nz.r.random() < c.qrm_callers => {
                    // half the time one of the W/VE stations around that may call us too (they
                    // tune from one JA to the next; not one calling us or in a QSO with us),
                    // busy with this one until the QSO is over; else a station we never hear again
                    let last: HashSet<&str> = self.last_cycle.iter().map(|x| x.1.as_str()).collect();
                    let free: Vec<usize> =
                        (0..self.pool.len()).filter(|&i| self.pool[i].busy_until < t && !last.contains(self.pool[i].call.as_str()) && self.pool[i].leave < t + 55.0).collect();
                    let f = run.f + nz.r.uniform(-40.0, 40.0);
                    if !free.is_empty() && nz.r.random() < 0.5 {
                        let i = free[nz.r.below(free.len())];
                        let p = &mut self.pool[i];
                        p.busy_until = t + 30.0;
                        run.caller = Some((p.call.clone(), p.qth.clone(), f, p.snr, p.kp.clone()));
                    } else {
                        let call = contest::wve_call(&mut nz.r);
                        let st = contest::state_of(&mut nz.r, &call);
                        let mut kp = Keying::caller(&mut nz.r);
                        kp.wpm = c.wpm(&mut nz.r);
                        let snr = c.snr(&mut nz.r);
                        run.caller = Some((call, st, f, snr, kp));
                    }
                    1
                }
                0 => 0,
                4 => 0,
                s => s + 1,
            };
            run.next_tx = t + len + if run.step == 0 { nz.r.uniform(2.0, 4.5) } else { nz.r.uniform(CALL_MIN_S, 1.2) };
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Answer {
    Ok,
    Correct,
    None,
}

/// A character's dots and dashes.
pub(crate) fn code(c: char) -> Option<&'static str> {
    MORSE.iter().find(|(m, _)| *m == c).map(|x| x.1)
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
/// Words a run-on copy is read into, as a person reads "5NNTU" or "JA1ABCJA1ABC": the decoder
/// drops the space when the word gap is keyed short (common). A word that is a call or a known
/// word stays whole; otherwise it is cut into the fewest pieces that are all calls or known
/// words, if it can be. The pieces share the word's times and confidence.
/// `extra`: more known words (the contest's states and "TEST").
fn split_runon(k: &Token, my: &str, extra: &[&str]) -> Vec<Token> {
    const KNOWN: &[&str] = &["5NN", "599", "TU", "R", "QSL", "73", "RR", "CQ", "DE", "K", "BK", "KN", "AGN", "?"];
    let ok = |w: &str| w == my || KNOWN.contains(&w) || extra.contains(&w) || is_call(w, my);
    let w: Vec<char> = k.text.chars().collect();
    if w.len() < 4 || ok(&k.text) {
        return vec![k.clone()];
    }
    // a call sent twice with no gap: "JA1ABCJA1ABC"
    if w.len() % 2 == 0 && w[..w.len() / 2] == w[w.len() / 2..] {
        let half: String = w[..w.len() / 2].iter().collect();
        if ok(&half) {
            return vec![Token { text: half.clone(), ..k.clone() }, Token { text: half, ..k.clone() }];
        }
    }
    // best[i]: cheapest reading of w[..i]: fewest pieces, then the most known words
    // ("HL3ANF 5NN", not the call-shaped "HL3A NF5NN")
    let n = w.len();
    let mut best: Vec<Option<(usize, usize)>> = vec![None; n + 1]; // (cost, start of last)
    best[0] = Some((0, 0));
    for i in 1..=n {
        for j in i.saturating_sub(10)..i {
            let Some((c, _)) = best[j] else { continue };
            let piece: String = w[j..i].iter().collect();
            if !ok(&piece) {
                continue;
            }
            let cost = c + if KNOWN.contains(&piece.as_str()) || extra.contains(&piece.as_str()) || piece == my { 9 } else { 10 };
            if best[i].is_none_or(|b| cost < b.0) {
                best[i] = Some((cost, j));
            }
        }
    }
    if best[n].is_none() {
        return vec![k.clone()];
    }
    let mut cuts = vec![];
    let mut i = n;
    while i > 0 {
        let j = best[i].unwrap().1;
        cuts.push(w[j..i].iter().collect::<String>());
        i = j;
    }
    cuts.reverse();
    cuts.into_iter().map(|text| Token { text, ..k.clone() }).collect()
}

pub fn is_call(w: &str, my: &str) -> bool {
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
    /// the engine channel that decoded it (None: the oracle's perfect copy)
    pub ch: Option<u64>,
    /// closed for lack of characters while its channel's carrier was still on: the decoder may
    /// have lost the rest of the word (a weak station's call cut short)
    pub open: bool,
}

#[derive(Default)]
struct Assembler {
    cur: Vec<(String, f64, f32)>,
    last_t: f64,
    /// the last word given out, if it was no call (see DISTILLCW_JOIN)
    prev: Option<Token>,
}

/// A word ends after this much decoded audio with no character (as qsosim): shorter cuts the
/// last letter off slow callers (B at 15 wpm follows the previous letter by ~1 s).
const WORD_GAP_DEFAULT: f64 = 1.5;

/// Silence on a channel after which the word being copied is taken as ended (experiment:
/// DISTILLCW_WORD_GAP overrides it).
fn env_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v != "0")
}

/// The soonest a station starts after our transmission ends, s (calls, replies, calls again).
const CALL_MIN_S: f64 = 0.4;

/// The receiver stays muted this long (s) after our transmission (semi break-in delay; the
/// user's rig, set from 0.5 to 0.3 s on 2026-12-19: at 0.5 s callers lose their first dots).
/// DISTILLCW_BREAK_IN=S another.
pub(crate) fn break_in_s() -> f64 {
    static G: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *G.get_or_init(|| std::env::var("DISTILLCW_BREAK_IN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.3))
}

/// The muted receiver: (hiss, sidetone amplitude), band noise = 1.
/// DISTILLCW_MUTE="HISS_DB,SIDETONE_DB": the audio stage's hiss under the band noise (default
/// -80: the IC-705's floor out of its passband is 75-90 dB down, and its audio is zero while it
/// sends), the sidetone as a station's SNR in 2500 Hz (default "off": the IC-705's network audio
/// has none)
fn mute_levels() -> (f32, f32) {
    static G: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
    *G.get_or_init(|| {
        let v = std::env::var("DISTILLCW_MUTE").unwrap_or_default();
        let mut it = v.split(',');
        let hiss: f64 = it.next().and_then(|x| x.trim().parse().ok()).unwrap_or(-80.0);
        let tone = match it.next().map(str::trim) {
            None | Some("off") => 0.0,
            x => {
                let snr: f64 = x.and_then(|x| x.parse().ok()).unwrap_or(10.0);
                (4.0 * 10f64.powf(snr / 10.0) * 2500.0 / (FS as f64 / 2.0)).sqrt()
            }
        };
        (10f64.powf(hiss / 20.0) as f32, tone as f32)
    })
}

fn rx_during_tx() -> bool {
    static G: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *G.get_or_init(|| env_flag("DISTILLCW_RX_DURING_TX"))
}

/// Experiment: a word also ends once its channel's carrier has been off for 5 dits (0.3 s at
/// least), so the last word of an over need not wait `word_gap()` (DISTILLCW_QUIET=1).
fn quiet_end() -> bool {
    static G: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *G.get_or_init(|| QUIET_SET.get().copied().unwrap_or_else(|| env_flag("DISTILLCW_QUIET")))
}

static QUIET_SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Sets what DISTILLCW_QUIET would (where there is no environment, as on WASM); before the
/// first word is read, and once.
pub fn set_quiet_end(on: bool) {
    let _ = QUIET_SET.set(on);
}

/// Dit length from a word's characters, each dated at its end.
pub(crate) fn env_f(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn dit_of(cur: &[(String, f64, f32)]) -> Option<f64> {
    if cur.len() < 2 {
        return None;
    }
    let rest: f64 = cur[1..].iter().flat_map(|x| x.0.chars()).map(|c| 3.0 + char_units(c)).sum();
    (rest > 0.0).then(|| (cur[cur.len() - 1].1 - cur[0].1) / rest)
}

fn word_gap() -> f64 {
    static G: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *G.get_or_init(|| std::env::var("DISTILLCW_WORD_GAP").ok().and_then(|v| v.parse().ok()).unwrap_or(WORD_GAP_DEFAULT))
}

/// Words from every channel's character stream: a word ends at a decoded space or after
/// WORD_GAP of decoded audio with nothing more; its confidence is its least sure character.
/// Length of a character in dits, the gap after it not included.
pub(crate) fn char_units(c: char) -> f64 {
    MORSE.iter().find(|(m, _)| *m == c).map_or(0.0, |(_, code)| code.chars().map(|x| if x == '-' { 4.0 } else { 2.0 }).sum::<f64>() - 1.0)
}

impl Token {
    /// When the word began. The decoder dates a character at its end, so `t_first` is the end
    /// of the first character (0.6 s late on median, 1.2 s p90): take that character off, at
    /// the speed the rest of the word was sent.
    pub fn start(&self) -> f64 {
        let cs: Vec<char> = self.text.chars().collect();
        if cs.len() < 2 {
            return self.t_first;
        }
        // dits from the end of the first character to the end of the last
        let rest: f64 = cs[1..].iter().map(|&c| 3.0 + char_units(c)).sum();
        let dit = (self.t_end - self.t_first) / rest.max(1.0);
        self.t_first - char_units(cs[0]) * dit
    }
}

/// The channel has been quiet for `dits` dits (at the word's speed) since the word's last
/// character: the word has most likely ended.
fn channel_quiet(ch: &crate::engine::Channel, a: &Assembler, dits: f64) -> bool {
    if a.cur.is_empty() {
        return false;
    }
    let horizon = ch.frame_time(ch.dec.frames_out);
    let dit = dit_of(&a.cur).unwrap_or(0.06).clamp(0.03, 0.12);
    let need = (dits * dit).max(env_f("DISTILLCW_QUIET_MIN", 0.2));
    horizon - a.last_t >= need && ch.quiet_since(a.last_t, need, env_f("DISTILLCW_QUIET_SNR", 8.0), env_f("DISTILLCW_QUIET_FRAC", 0.5))
}

/// The decoder still holds a character of the word that ended at `last_t` so far: its peek puts
/// one out before the next space, within a word gap.
fn more_to_come(ch: &crate::engine::Channel, last_t: f64) -> bool {
    let end = ch.dec.heard_end_frame();
    let Ok(ev) = ch.dec.peek() else { return false };
    ev.iter().find(|e| e.frame < end).is_some_and(|e| e.ch != " " && ch.frame_time(e.frame) - last_t < WORD_GAP_DEFAULT)
}

fn collect_tokens(e: &mut Engine, asm: &mut BTreeMap<u64, Assembler>, chars: &mut Vec<f64>, quiet_ok: bool, deaf: &[(f64, f64)]) -> Vec<Token> {
    let mut out = vec![];
    for ch in e.channels.iter_mut() {
        let ev = ch.dec.events.as_mut().map(std::mem::take).unwrap_or_default();
        let a = asm.entry(ch.id).or_default();
        let flush = |a: &mut Assembler, out: &mut Vec<Token>, open: bool| {
            if a.cur.is_empty() {
                return;
            }
            let (t0, t1) = (a.cur[0].1, a.cur[a.cur.len() - 1].1);
            let text: String = a.cur.iter().map(|x| x.0.as_str()).collect();
            let conf = a.cur.iter().map(|x| x.2).fold(1.0, f32::min);
            a.cur.clear();
            let k = Token { text: strip_de(&text, ""), t_first: t0, t_end: t1, conf, f: ch.f, level: ch.level_between(t0, t1), ch: Some(ch.id), open };
            // a call the decoder split in two ("JN 0K", "EA 1WYU": a space put in a letter
            // gap): two words, neither a call, that make one when joined (DISTILLCW_JOIN=1; no gain
            // in the Single demo, 60 seeds, 2026-12-13)
            let joined = a.prev.take().filter(|p| {
                env_flag("DISTILLCW_JOIN")
                    && !is_call(&k.text, "")
                    && !EXCH.contains(&p.text.as_str())
                    && k.t_first - p.t_end < 2.0
                    && is_call(&format!("{}{}", p.text, k.text), "")
            });
            if let Some(p) = joined {
                out.push(Token { text: format!("{}{}", p.text, k.text), t_first: p.t_first, conf: p.conf.min(k.conf), level: p.level.max(k.level), ..k.clone() });
            }
            a.prev = (!is_call(&k.text, "")).then(|| k.clone());
            out.push(k);
        };
        for c in ev {
            let t = ch.frame_time(c.frame);
            if c.ch == " " || deaf.iter().any(|&(a, b)| t >= a && t <= b) {
                flush(a, &mut out, false);
            } else {
                a.cur.push((c.ch, t, c.prob));
                a.last_t = t;
                chars.push(t);
            }
        }
        let horizon = ch.frame_time(ch.dec.frames_out);
        let quiet = quiet_ok && channel_quiet(ch, a, env_f("DISTILLCW_QUIET_DITS", 3.0)) && !more_to_come(ch, a.last_t);
        if !a.cur.is_empty() && (horizon - a.last_t > word_gap() || quiet) {
            // no more characters, but the carrier is still on: the rest may be lost
            let open = !quiet && ch.on_after(a.last_t + 0.2, 8.0);
            if env_flag("DISTILLCW_FLUSHTRACE") {
                let text: String = a.cur.iter().map(|x| x.0.as_str()).collect();
                let now = ch.nb_hist.back().map_or(0.0, |x| x.0);
                eprintln!("FLUSH {now:.2} {text} f {:.0} last_t {:.2} horizon {:.2} quiet {quiet} open {open}", ch.f, a.last_t, horizon);
            }
            flush(a, &mut out, open);
        }
    }
    asm.retain(|id, _| e.channels.iter().any(|c| c.id == *id));
    out
}

/// What the decoder copied since the last look.
pub struct Heard {
    /// words that have ended (run-on copies read into words)
    pub words: Vec<Token>,
    /// words still being copied
    pub pending: Vec<Token>,
    /// words still being copied whose channel has gone quiet for `Listener::quiet_dits` dits
    /// (the word has most likely ended; the decoder has not yet said so)
    pub quiet_pending: Vec<Token>,
    /// when characters were decoded (any channel)
    pub chars: Vec<f64>,
    /// the engine's time now
    pub now: f64,
}

/// Turns the engine's character events into words, channel by channel.
#[derive(Default)]
pub struct Listener {
    asm: BTreeMap<u64, Assembler>,
    /// end a word once its channel has gone quiet (`quiet_end`), not only after WORD_GAP of
    /// decoded audio; None: as DISTILLCW_QUIET says
    pub quiet: Option<bool>,
    /// our own transmissions (start, end of the receiver's mute): what is decoded then is our
    /// sidetone, never a caller; its characters are dropped one by one and end the word
    pub deaf: Vec<(f64, f64)>,
    /// more known words for run-on copies (the contest's states)
    pub extra: &'static [&'static str],
}

impl Listener {
    /// Words since the last call. `my`: our call (kept whole in run-on copies; "" if unknown).
    pub fn take(&mut self, e: &mut Engine, my: &str) -> Heard {
        e.record_events = true;
        let mut chars = vec![];
        let words = collect_tokens(e, &mut self.asm, &mut chars, self.quiet.unwrap_or_else(quiet_end), &self.deaf);
        let pending = pending_tokens(e, &self.asm).iter().flat_map(|k| split_runon(k, my, self.extra)).collect();
        let dits = env_f("DISTILLCW_EARLY_DITS", 3.0);
        let quiet_pending = pending_tokens(e, &self.asm)
            .into_iter()
            .filter(|k| {
                let (Some(ch), Some(a)) = (e.channels.iter().find(|c| Some(c.id) == k.ch), k.ch.and_then(|id| self.asm.get(&id))) else { return false };
                channel_quiet(ch, a, dits)
            })
            .collect();
        Heard { words, pending, quiet_pending, chars, now: e.t() }
    }
}

/// Words still being assembled (what the screen shows of a word not yet ended).
fn pending_tokens(e: &Engine, asm: &BTreeMap<u64, Assembler>) -> Vec<Token> {
    e.channels
        .iter()
        .filter_map(|ch| {
            let a = asm.get(&ch.id)?;
            if a.cur.is_empty() {
                return None;
            }
            let (t0, t1) = (a.cur[0].1, a.cur[a.cur.len() - 1].1);
            let text: String = a.cur.iter().map(|x| x.0.as_str()).collect();
            let conf = a.cur.iter().map(|x| x.2).fold(1.0, f32::min);
            Some(Token { text: strip_de(&text, ""), t_first: t0, t_end: t1, conf, f: ch.f, level: ch.level_between(t0, t1), ch: Some(ch.id), open: false })
        })
        .collect()
}

// ------------------------------------------------------------------ picker
/// Where a round of calls starts. `Tx`: at the end of our transmission (the demo knows it).
/// `Gap(g)`: at the first character decoded after `g` seconds with none on the whole band,
/// all a receive-only decoder has to go by (the receiver hears nothing while we send).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Rounds {
    Tx,
    Gap(f64),
}

impl std::str::FromStr for Rounds {
    type Err = String;
    /// "tx", or "gap" / "gap:SECONDS" (default 1.6 s: the closest to our transmissions in the demo)
    fn from_str(s: &str) -> Result<Self, String> {
        match s.split_once(':') {
            None if s == "tx" => Ok(Rounds::Tx),
            None if s == "gap" => Ok(Rounds::Gap(1.6)),
            Some(("gap", g)) => g.parse().map(Rounds::Gap).map_err(|e| format!("{s}: {e}")),
            _ => Err(format!("{s}: expected tx, gap or gap:SECONDS")),
        }
    }
}

/// A call or fragment of the current round, for the screen.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PickWord {
    pub text: String,
    /// when it began
    pub t: f64,
    pub f: f64,
    pub ch: Option<u64>,
    /// how sure the decoder was of its least sure character (best copy)
    pub conf: f32,
    pub level: f64,
    /// a whole call (else a fragment)
    pub call: bool,
    /// copied well enough to answer
    pub cand: bool,
    /// another signal near it while it was sent
    pub crowded: bool,
    /// still being copied
    pub live: bool,
    /// copies this round
    pub n: usize,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PickAdvice {
    pub text: String,
    pub f: f64,
    pub ch: Option<u64>,
    /// a fragment: send "<text>?"
    pub partial: bool,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PickView {
    /// when the round began
    pub from: f64,
    /// the burst looks over
    pub over: bool,
    /// something was copied this round (over and no advice: AGN?)
    pub active: bool,
    pub advice: Option<PickAdvice>,
    /// the station picked up, kept through its QSO (rounds come and go meanwhile). A receive-
    /// only decoder cannot see the QSO end: it keeps the last call advised until it advises
    /// another; the demo replaces it with the station the operator is working.
    pub picked: Option<PickAdvice>,
    pub words: Vec<PickWord>,
    /// how sure every character of a call must be for the picker to answer it
    pub theta: f32,
}

/// How the picker treats a crowded call: another signal copied within `hz` of it while it
/// was sent (zero-beat callers jumble; a good operator takes a clear one off frequency).
#[derive(Debug, Clone, Copy)]
pub struct Crowd {
    /// 0: no crowd rule
    pub hz: f64,
    /// a crowded call is answered only when every character is this sure ...
    pub conf: f32,
    /// ... or (if set) it was copied the same twice
    pub twice: bool,
    /// take a clear call before a crowded one (after an S9+ station)
    pub prefer_clear: bool,
    /// take the call least likely to need a correction: the earliest of the sure, clear and
    /// unambiguous ones, else of the unambiguous ones (after an S9+ station). Copied twice is
    /// no merit: calling twice is bad manners, like a late call (user, 2026-12-13).
    pub reliable_first: bool,
    /// a call copied the same twice may be answered though less sure than theta
    pub twice_ok: bool,
    /// the surest call first, how early it came only breaks ties (user, 2026-12-13)
    pub conf_first: bool,
    /// a call begun this long after the round began is a late call: never taken
    pub late_after: Option<f64>,
}

impl Crowd {
    pub fn off() -> Self {
        Self { hz: 0.0, conf: 0.9, twice: true, prefer_clear: false, reliable_first: false, twice_ok: true, conf_first: false, late_after: None }
    }
}

/// What to send to the round's callers.
#[derive(Debug, Clone)]
pub enum Advice {
    /// a call copied well enough to answer
    Call(Token),
    /// only part of a call came through: send "<frag>?"
    Partial(Token),
}

/// Which station to pick up, from the decoder's copy alone: the part of the operator a
/// receive-only decoder can do. Keeps the words heard since the round began; a call copied
/// with every character sure (or the same twice) is a candidate; an S9+ station is taken
/// first, else the earliest caller. No list of known calls (the demo's callers come from it).
pub struct Picker {
    my: String,
    pub theta: f32,
    strong_db: f64,
    pub rounds: Rounds,
    /// when the current round began
    pub from: f64,
    /// rounds begun so far
    pub n_rounds: usize,
    words: Vec<Token>,
    /// words on screen not yet ended
    pub pending: Vec<Token>,
    last_char: f64,
    /// the last call advised (see `PickView::picked`)
    held: Option<PickAdvice>,
    pub crowd: Crowd,
    /// call-like words of the previous round (a station that called then and calls again)
    prev: Vec<Token>,
    /// only calls that can be calling us are answered (contest: W/VE only, `contest::is_wve`;
    /// a call outside that is a miscopy, or another run station); None: any call
    pub valid: Option<fn(&str) -> bool>,
    /// other run stations no contact for us (contest: a JA running), found on the band by
    /// the skimmer (`Demo::scan`): (pitch, remembered until). A contact's call heard there is
    /// calling that station, not us
    pub runs: Vec<(f64, f64)>,
}

impl Picker {
    /// Confidence a call needs, as measured best (2026-12-13, 30-60 seeds): 0.7 in a pileup
    /// worked by the skimmer, 0.5 with the single decoder (a wrong pick costs one correction,
    /// about as long as the AGN? it saves; the call-back catches it).
    pub const THETA_PILEUP: f32 = 0.7;
    pub const THETA_SINGLE: f32 = 0.5;

    pub fn new(my: &str, rounds: Rounds) -> Self {
        Self { my: my.into(), theta: 0.9, strong_db: 15.0, rounds, from: 0.0, n_rounds: 0, words: vec![], pending: vec![], last_char: -1e9, held: None, crowd: Crowd::off(), prev: vec![], valid: None, runs: vec![] }
    }

    fn begin(&mut self, t: f64) {
        self.from = t;
        let my = self.my.clone();
        self.prev = self.words.iter().filter(|k| k.t_end < t - 0.2 && is_call(&k.text, &my)).cloned().collect();
        self.words.retain(|k| k.t_end >= t - 0.2);
        self.n_rounds += 1;
    }

    /// Our transmission ends at `t` (used only with `Rounds::Tx`).
    pub fn tx_end(&mut self, t: f64) {
        if self.rounds == Rounds::Tx {
            self.begin(t);
        }
    }

    /// Characters were decoded at these times (any channel).
    pub fn activity(&mut self, times: &[f64]) {
        let mut ts = times.to_vec();
        ts.sort_by(f64::total_cmp);
        for t in ts {
            if let Rounds::Gap(g) = self.rounds {
                if t - self.last_char >= g {
                    self.begin(t);
                }
            }
            self.last_char = self.last_char.max(t);
        }
    }

    /// A receive-only decoder: take what was copied (the demo's operator does this itself).
    pub fn listen(&mut self, h: Heard) {
        let words: Vec<Token> = h.words.iter().flat_map(|k| split_runon(k, &self.my, &[])).collect();
        self.activity(&h.chars);
        self.feed(&words);
        self.pending = h.pending;
        let over = h.now - self.last_char >= Self::OVER;
        if let Some(Advice::Call(k)) = self.advice(over) {
            if self.held.as_ref().is_none_or(|a| a.text != k.text) {
                self.held = Some(PickAdvice { text: k.text, f: k.f, ch: k.ch, partial: false });
            }
        }
    }

    /// No character on the band for this long: the burst looks over (the decoder's guess; the
    /// demo's operator goes by ear).
    const OVER: f64 = 1.3;

    /// For the screen: this round's calls and fragments, earliest first, and the advice. The
    /// burst counts as over after `OVER` s with no character on the band (the decoder's guess;
    /// the demo's operator goes by ear).
    pub fn view(&self, now: f64) -> PickView {
        let over = now - self.last_char >= Self::OVER;
        let cands = self.calls(over);
        let advice = self.advice(over);
        let pending: Vec<&Token> = self.pending.iter().collect();
        let mut words: Vec<PickWord> = vec![];
        for k in self.heard(true) {
            let call = is_call(&k.text, &self.my);
            if !call && !is_fragment(&k.text, &self.my) {
                continue;
            }
            let live = pending.iter().any(|p| std::ptr::eq(*p, k));
            if let Some(w) = words.iter_mut().find(|w| w.text == k.text) {
                w.n += 1;
                w.conf = w.conf.max(k.conf);
                w.live |= live;
                continue;
            }
            words.push(PickWord {
                text: k.text.clone(),
                t: k.t_first,
                f: k.f,
                ch: k.ch,
                conf: k.conf,
                level: k.level,
                call,
                cand: cands.iter().any(|c| c.text == k.text),
                crowded: self.crowded(k),
                live,
                n: 1,
            });
        }
        words.sort_by(|a, b| a.t.total_cmp(&b.t));
        let advice = advice.map(|a| {
            let (k, partial) = match a {
                Advice::Call(k) => (k, false),
                Advice::Partial(k) => (k, true),
            };
            PickAdvice { text: k.text, f: k.f, ch: k.ch, partial }
        });
        PickView { from: self.from, over, active: self.last_char >= self.from - 0.2, advice, picked: self.held.clone(), words, theta: self.theta }
    }

    /// Words that have ended.
    pub fn feed(&mut self, words: &[Token]) {
        let from = self.from;
        self.words.extend(words.iter().filter(|k| k.t_end >= from - 0.2).cloned());
    }

    /// Words of this round; with `all`, also those not yet ended.
    pub fn heard(&self, all: bool) -> Vec<&Token> {
        let extra = self.pending.iter().filter(|k| all && k.t_end >= self.from - 0.2);
        self.words.iter().chain(extra).collect()
    }

    /// How long another station's run frequency is remembered after it was last heard there, s,
    /// and how close to it a word counts as its traffic, Hz.
    const RUN_MEMORY_S: f64 = 300.0;
    const RUN_HZ: f64 = 50.0;

    /// Another station that is no contact for us runs here (`runs`, as of `t`).
    pub fn mark_run(&mut self, f: f64, t: f64) {
        let until = t + Self::RUN_MEMORY_S;
        match self.runs.iter_mut().find(|r| (r.0 - f).abs() <= Self::RUN_HZ) {
            Some(r) => *r = (f, until),
            None => self.runs.push((f, until)),
        }
        self.runs.retain(|r| r.1 >= t);
    }

    /// At this pitch another station runs that is no contact for us (`runs`).
    pub fn near_run(&self, f: f64) -> bool {
        self.runs.iter().any(|r| (r.0 - f).abs() <= Self::RUN_HZ)
    }

    /// Calls copied well enough to answer.
    pub fn calls(&self, all: bool) -> Vec<Token> {
        let mut best: BTreeMap<&str, (&Token, usize)> = BTreeMap::new();
        for k in self.heard(all).into_iter().filter(|k| is_call(&k.text, &self.my) && self.valid.is_none_or(|v| v(&k.text)) && !self.near_run(k.f)) {
            let b = best.entry(&k.text).or_insert((k, 0));
            b.1 += 1;
            if k.conf > b.0.conf {
                b.0 = k;
            }
        }
        best.into_values()
            .filter(|(k, n)| {
                if self.crowded(k) {
                    k.conf >= self.crowd.conf || (self.crowd.twice && *n >= 2)
                } else {
                    k.conf >= self.theta || (self.crowd.twice_ok && *n >= 2) || self.again(k)
                }
            })
            .map(|(k, _)| k.clone())
            .collect()
    }

    /// DISTILLCW_XROUND=C: the same call was copied, at C or surer both times, from the same
    /// pitch in the previous round too (it called, we sent AGN?, it called again): two
    /// independent copies that agree.
    fn again(&self, k: &Token) -> bool {
        let c = env_f("DISTILLCW_XROUND", 2.0) as f32;
        k.conf >= c && self.prev.iter().any(|j| j.text == k.text && j.conf >= c && (j.f - k.f).abs() <= 20.0)
    }

    /// Another call-like copy close to this one (a character missing, extra or 1-2 off) came
    /// from the same station's pitch this round: which reading is right is not clear.
    fn ambiguous(&self, k: &Token) -> bool {
        self.heard(true).into_iter().any(|j| {
            j.text != k.text
                && j.text.len() >= 3
                && (j.f - k.f).abs() <= 30.0
                && j.text.chars().any(|c| c.is_ascii_digit())
                && (j.text.contains(&k.text) || k.text.contains(&j.text) || edit_distance(&j.text, &k.text) <= 2)
        })
    }

    fn crowded_at(&self, k: &Token, hz: f64) -> bool {
        let other = |j: &Token| match (j.ch, k.ch) {
            (Some(a), Some(b)) => a != b,
            _ => (j.f - k.f).abs() > 5.0,
        };
        self.heard(true).into_iter().any(|j| other(j) && (j.f - k.f).abs() < hz && j.t_first <= k.t_end && j.t_end >= k.t_first)
    }

    /// Another signal was copied within `crowd.hz` of this word while it was sent.
    pub fn crowded(&self, k: &Token) -> bool {
        if self.crowd.hz <= 0.0 {
            return false;
        }
        let other = |j: &Token| match (j.ch, k.ch) {
            (Some(a), Some(b)) => a != b,
            _ => (j.f - k.f).abs() > 5.0,
        };
        self.heard(true)
            .into_iter()
            .any(|j| other(j) && (j.f - k.f).abs() < self.crowd.hz && j.t_first <= k.t_end && j.t_end >= k.t_first)
    }

    fn choose(&self, calls: &[Token]) -> Option<Token> {
        let kept: Vec<Token>;
        let calls = match self.crowd.late_after {
            Some(l) => {
                kept = calls.iter().filter(|k| k.start() - self.from <= l).cloned().collect();
                if std::env::var_os("DISTILLCW_LATE").is_some() {
                    for k in calls {
                        eprintln!("LATE? {:.2} {} {:.2} {}", k.start() - self.from, k.text, k.conf, k.start() - self.from > l);
                    }
                }
                &kept[..]
            }
            None => calls,
        };
        if self.crowd.conf_first {
            // surest; then one with no similar copy beside it, then clear, then earliest
            return calls
                .iter()
                .max_by(|a, b| {
                    a.conf
                        .total_cmp(&b.conf)
                        .then((!self.ambiguous(a)).cmp(&!self.ambiguous(b)))
                        .then((!self.crowded_at(a, 60.0)).cmp(&!self.crowded_at(b, 60.0)))
                        .then(b.t_first.total_cmp(&a.t_first))
                })
                .cloned();
        }
        let mut lv: Vec<f64> = calls.iter().map(|k| k.level).collect();
        lv.sort_by(|a, b| b.total_cmp(a));
        if lv.len() > 1 && lv[0] - lv[1] >= self.strong_db {
            return calls.iter().max_by(|a, b| a.level.total_cmp(&b.level)).cloned();
        }
        if self.crowd.reliable_first {
            let earliest = |v: Vec<&Token>| v.into_iter().min_by(|a, b| a.t_first.total_cmp(&b.t_first).then(b.conf.total_cmp(&a.conf))).cloned();
            let plain: Vec<&Token> = calls.iter().filter(|k| !self.ambiguous(k)).collect();
            let sure: Vec<&Token> = plain.iter().copied().filter(|k| !self.crowded_at(k, 60.0) && k.conf >= 0.97).collect();
            return if !sure.is_empty() {
                earliest(sure)
            } else if !plain.is_empty() {
                earliest(plain)
            } else {
                earliest(calls.iter().collect())
            };
        }
        let clear: Vec<&Token> = calls.iter().filter(|k| !self.crowded(k)).collect();
        let pool: Vec<&Token> = if self.crowd.prefer_clear && !clear.is_empty() { clear } else { calls.iter().collect() };
        pool.into_iter().min_by(|a, b| a.t_first.total_cmp(&b.t_first).then(b.conf.total_cmp(&a.conf))).cloned()
    }

    fn fragment(&self, all: bool) -> Option<Token> {
        let mut f: Vec<&Token> = self.heard(all).into_iter().filter(|k| is_fragment(&k.text, &self.my) && k.conf >= self.theta && !self.near_run(k.f)).collect();
        f.sort_by(|a, b| b.text.len().cmp(&a.text.len()).then(a.t_first.total_cmp(&b.t_first)));
        // '~': the human model's mark for a word whose later characters were lost
        f.first().map(|k| Token { text: k.text.trim_end_matches('~').chars().take(4).collect(), ..(*k).clone() })
    }

    /// The station to pick up now. With `all` (the burst is over), also unfinished words, and
    /// a partial call when no whole one came through.
    pub fn advice(&self, all: bool) -> Option<Advice> {
        if let Some(k) = self.choose(&self.calls(all)) {
            return Some(Advice::Call(k));
        }
        if all { self.fragment(all).map(Advice::Partial) } else { None }
    }
}

// ------------------------------------------------------------------ operator
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Stats {
    pub qsos: usize,
    pub busts: usize,
    /// QSOs with a station already in the log (counted in `qsos`)
    pub dupes: usize,
    pub corrections: usize,
    pub agn: usize,
    pub partials: usize,
    pub cq: usize,
    /// picks whose call was wrong (the station had to correct us)
    pub wrong_picks: usize,
    /// corrections sent although the call we had sent was right (a reply misread)
    pub needless: usize,
    /// corrected QSOs closed at once with "<call> TU <MY>"
    pub shortcuts: usize,
    /// contest: QSOs logged with the right call but the wrong state (lost in log checking)
    pub exch_wrong: usize,
    /// contest: "ST?" sent
    pub st_asks: usize,
    /// contest: QSOs given up for want of the state
    pub exch_lost: usize,
}

/// A correction we sent, for analysis.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Correction {
    pub t: f64,
    pub from: String,
    pub to: String,
    /// the call we had sent was right
    pub needless: bool,
    /// sent because something call-like came with the report (not a call 1-2 off)
    pub unread: bool,
    /// truth: the station answering
    pub who: Option<String>,
    /// what we heard near its pitch
    pub heard: String,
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
    /// truth: who answered our "<call> 5NN" (None: nobody), and the call we sent
    pub answered: Option<String>,
    pub sent: String,
    /// contest: the state logged, and whether it is the one the station sent
    pub exch: String,
    pub exch_ok: bool,
    /// contest: a station already in the log (worked as any QSO; no points)
    pub dupe: bool,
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
    pub lock_f: Option<f64>,
    /// the engine channel of the station we answer (what the GUI focuses)
    pub lock_ch: Option<u64>,
    retries: usize,
    /// corrected calls sent this QSO
    corrected: usize,
    answering: Option<String>,

    answer_kind: Answer,
    pub sends: Vec<Sent>,
    pub log: Vec<Qso>,
    pub corrections: Vec<Correction>,
    /// where the time goes: kind of our over -> (count, seconds from its start to our next over)
    pub time_by: std::collections::BTreeMap<&'static str, (usize, f64)>,
    last_over: Option<(&'static str, f64)>,
    since_id: usize,
    id_every: usize,
    /// words on screen not yet ended; read once the caller has stopped (by ear)
    pending: Vec<Token>,
    /// pending words on a quiet channel (see `Heard::quiet_pending`)
    pub quiet_pending: Vec<Token>,
    /// who to pick up: the operator answers what it advises
    pub picker: Picker,
    /// the station sent its call back with the report and we copied it this sure: log it and
    /// close with "<call> TU <MY>" at once (None: always send "<call> 5NN" again for its TU)
    pub shortcut: Option<f32>,
    /// a contest run: the exchange carries the state (`<CALL> 5NN <POWER>`, `TU 5NN MA`)
    pub contest: Option<Contest>,
    /// contest: the states copied in this QSO so far (each over's), and "ST?" sent in it
    qso_states: Vec<(String, f32)>,
    st_asks: usize,
    /// contest: our last transmission was a partial call (the station sends its call and
    /// exchange: wait for the whole over before answering)
    asked_partial: bool,
    /// contest: the station's report came with its call, before we sent ours
    pre_report: bool,
}

impl Operator {
    pub fn new(my: &str, wpm: f64) -> Self {
        Self {
            my: my.into(),
            keying: Keying::exact(wpm),
            react: 0.3,
            latency: std::env::var("DISTILLCW_LATENCY").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
            stats: Stats::default(),
            state: State::Idle,
            tokens: vec![],
            tx_end: 0.0,
            listen_from: 0.0,
            last_arrival: -1e9,
            last_act: -1e9,
            sent: String::new(),
            lock_f: None,
            lock_ch: None,
            retries: 0,
            corrected: 0,
            answering: None,
            answer_kind: Answer::None,
            sends: vec![],
            log: vec![],
            corrections: vec![],
            time_by: Default::default(),
            last_over: None,
            since_id: 0,
            id_every: 4,
            pending: vec![],
            quiet_pending: vec![],
            picker: Picker::new(my, Rounds::Tx),
            shortcut: None,
            contest: None,
            qso_states: vec![],
            st_asks: 0,
            asked_partial: false,
            pre_report: false,
        }
    }

    /// Our exchange for a call: "<CALL> 5NN", with our power in a contest.
    fn exch_msg(&self, call: &str) -> String {
        match &self.contest {
            Some(c) => format!("{call} 5NN {}", c.power),
            None => format!("{call} 5NN"),
        }
    }

    /// Words the contest adds to what a run-on copy may be read into.
    fn extra_words(&self) -> &'static [&'static str] {
        if self.contest.is_some() { contest::STATES } else { &[] }
    }

    fn send(&mut self, w: &mut World, text: &str, t: f64) -> f64 {
        let t0 = t + self.react;
        let kind = if text == "AGN?" {
            "agn"
        } else if text == "ST?" {
            "st"
        } else if text.ends_with('?') {
            "partial"
        } else if text.contains("5NN") {
            if self.corrected > 0 { "correct" } else if self.retries > 0 { "repeat" } else { "answer" }
        } else if text.starts_with("CQ") {
            "cq"
        } else {
            "tu"
        };
        if let Some((k, t_prev)) = self.last_over.replace((kind, t0)) {
            let e = self.time_by.entry(k).or_default();
            e.0 += 1;
            e.1 += t0 - t_prev;
        }
        self.tx_end = w.transmit_own(text, t0, &self.keying);
        self.picker.tx_end(self.tx_end);
        self.sends.push(Sent { t: t0, t1: self.tx_end, text: text.into() });
        if self.sends.len() > 200 {
            self.sends.drain(..100);
        }
        self.listen_from = self.tx_end;
        self.tokens.clear();
        self.last_arrival = -1e9;
        self.tx_end
    }

    /// `chars`: when the decoder put out characters (any channel), for the picker's rounds.
    fn step(&mut self, w: &mut World, t: f64, new: Vec<Token>, chars: &[f64]) {
        let my = self.my.clone();
        let extra = self.extra_words();
        let words: Vec<Token> = new.iter().flat_map(|k| split_runon(k, &my, extra)).collect();
        self.picker.activity(chars);
        self.picker.feed(&words);
        if t < self.tx_end {
            return;
        }
        let fresh: Vec<Token> = words.into_iter().filter(|k| k.t_end >= self.listen_from - 0.2).collect();
        if !fresh.is_empty() {
            self.tokens.extend(fresh);
            self.last_arrival = t;
        }
        // the over we wait for: in a QSO, the station worked (others calling on do not hold
        // it up; DISTILLCW_LOCKOVER=1), else anyone
        let act = match (self.state, self.lock_f) {
            (State::Exchange, Some(f)) if env_flag("DISTILLCW_LOCKOVER") => w.active_near(t, f, 30.0),
            _ => w.active(t),
        };
        if act {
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
        let cq = if self.contest.is_some() { format!("CQ TEST {}", self.my) } else { format!("CQ {}", self.my) };
        let end = self.send(w, &cq, t);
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

    /// `DISTILLCW_ROUNDLOG=FILE`: one JSON line per decision on the callers (a call answered,
    /// a partial call, AGN?), with what the operator heard and what was on the air (the truth,
    /// for measurement only: nothing here feeds a decision). `DISTILLCW_ROUNDTAG` labels the run.
    fn roundlog(&self, w: &World, t: f64, lf: f64, kind: &str, pick: Option<&Token>, answer: Option<(Answer, Option<String>)>) {
        let Some(path) = std::env::var_os("DISTILLCW_ROUNDLOG") else { return };
        let tok = |k: &Token| serde_json::json!({"text": k.text, "f": k.f, "conf": k.conf, "s": k.start() - lf, "e": k.t_end - lf, "level": k.level});
        let heard: Vec<_> = self.heard_words(true).into_iter().filter(|k| k.t_end >= lf - 0.2).map(|k| tok(k)).collect();
        let truth: Vec<_> = w
            .txs
            .iter()
            .filter(|x| !x.who.is_empty() && x.t1 >= lf - 1.0 && x.t0 <= t)
            .map(|x| serde_json::json!({"who": x.who.trim_start_matches('#'), "text": x.text, "f": x.f, "snr": x.snr, "s": x.t0 - lf, "e": x.t1 - lf, "foreign": is_qrm(&x.who)}))
            .collect();
        let qrm: Vec<_> = w.noise.qrm.iter().filter(|q| q.until >= t).map(|q| serde_json::json!({"call": q.call, "f": q.f})).collect();
        let line = serde_json::json!({
            "tag": std::env::var("DISTILLCW_ROUNDTAG").unwrap_or_default(),
            "t": t, "lf": lf, "kind": kind, "pitch": w.pitch.center, "state": format!("{:?}", self.state),
            "pick": pick.map(|k| tok(k)),
            "answer": answer.as_ref().map(|a| format!("{:?}", a.0)), "answered_by": answer.and_then(|a| a.1),
            "heard": heard, "truth": truth, "qrm": qrm, "pool": w.pool.len(),
        });
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "{line}");
        }
    }

    fn decide_call(&mut self, w: &mut World, t: f64) {
        let Some(over) = self.burst_over(t) else {
            self.cq(w, t);
            return;
        };
        // the picker's advice; we know when we sent, so advice from words before that is old
        let listen_from = self.listen_from;
        let advice = self.picker.advice(over).filter(|a| match a {
            Advice::Call(k) | Advice::Partial(k) => k.t_end >= listen_from - 0.2,
        });
        // the call's last word was cut off while its carrier was still on (the decoder gave up
        // on the rest: "JA9Q" of JA9QY): once the burst is over, ask for it as a partial call
        let advice = match advice {
            Some(Advice::Call(k)) if k.open && env_flag("DISTILLCW_OPEN_PARTIAL") => {
                if over { Some(Advice::Partial(k)) } else { None }
            }
            a => a,
        };
        // a call fully copied is answered at once (the decoder has already shown the whole word);
        // otherwise wait for the burst to end before a partial call or AGN?
        let call = match &advice {
            // copied short while the station may still be sending: wait for the burst to end
            Some(Advice::Call(k)) if k.open && !over && env_flag("DISTILLCW_WAIT_OPEN") => None,
            Some(Advice::Call(k)) => Some(k.clone()),
            _ => None,
        };
        if !over && (call.is_none() || (self.contest.is_some() && self.asked_partial)) {
            return;
        }
        let asked_partial = std::mem::take(&mut self.asked_partial);
        if let Some(pick) = call {
            if env_flag("DISTILLCW_PICKLAT") {
                // when the round's callers' calls ended (truth), against when we answer
                let ends: Vec<(String, f64)> = w.txs.iter()
                    .filter(|x| !x.who.is_empty() && x.t0 >= listen_from - 0.5 && x.t0 <= t)
                    .map(|x| (x.who.clone(), x.t1)).collect();
                let first = ends.iter().map(|e| e.1).fold(f64::INFINITY, f64::min);
                let last = ends.iter().map(|e| e.1).fold(f64::NEG_INFINITY, f64::max);
                let its = ends.iter().find(|e| e.0 == pick.text).map(|e| e.1);
                eprintln!("PICKLAT over {} conf {:.2} t {:.2} first_end {:.2} last_end {:.2} its_end {} word_end {:.2} n {}",
                    over, pick.conf, t - listen_from, first - listen_from, last - listen_from,
                    its.map_or("none".into(), |v| format!("{:.2}", v - listen_from)), pick.t_end - listen_from, ends.len());
            }
            self.sent = pick.text.clone();
            self.lock_f = Some(pick.f);
            self.lock_ch = pick.ch;
            self.retries = 0;
            self.corrected = 0;
            self.qso_states.clear();
            self.st_asks = 0;
            self.pre_report = false;
            if self.contest.is_some() && asked_partial {
                // its answer to our partial: call, report and state; keep them for the QSO
                let near: Vec<(String, f32, bool)> = self
                    .heard_words(true)
                    .iter()
                    .filter(|k| (k.f - pick.f).abs() <= 30.0 && k.t_end >= listen_from - 0.2)
                    .map(|k| (k.text.clone(), k.conf, REPORT.contains(&k.text.as_str()) || (k.text.len() >= 2 && k.text.chars().all(|c| "5NESIHT9U".contains(c)) && k.text.chars().any(|c| "5N9".contains(c)))))
                    .collect();
                self.pre_report = near.iter().any(|x| x.2);
                self.qso_states = near.into_iter().filter(|x| contest::STATES.contains(&x.0.as_str())).map(|x| (x.0, x.1)).collect();
            }
            let msg = self.exch_msg(&pick.text);
            let end = self.send(w, &msg, t);
            (self.answer_kind, self.answering) = w.answer(&pick.text, end);
            self.roundlog(w, t, listen_from, "call", Some(&pick), Some((self.answer_kind, self.answering.clone())));
            if self.answer_kind == Answer::Correct {
                self.stats.wrong_picks += 1;
                if env_flag("DISTILLCW_PICKTRACE") {
                    let who = self.answering.clone().unwrap_or_default();
                    let txs: Vec<String> = w
                        .txs
                        .iter()
                        .filter(|x| x.who == who && x.t1 >= listen_from - 15.0)
                        .map(|x| format!("{:?} {:.2}-{:.2} snr {:.0}", x.text, x.t0 - listen_from, x.t1 - listen_from, x.snr))
                        .collect();
                    let near: Vec<String> = w
                        .txs
                        .iter()
                        .filter(|x| !x.who.is_empty() && x.who != who && (x.f - pick.f).abs() <= 60.0 && x.t1 >= listen_from - 0.5 && x.t0 <= t)
                        .map(|x| format!("{} {:.0}Hz", x.who, x.f - pick.f))
                        .collect();
                    eprintln!(
                        "WRONGPICK {:.1} picked {} ({:.0}%) {:.2}-{:.2} | {} txs [{}] | near [{}]",
                        t, pick.text, pick.conf * 100.0, pick.start() - listen_from, pick.t_end - listen_from, who, txs.join("; "), near.join(", ")
                    );
                }
            }
            self.state = State::Exchange;
            return;
        }
        if std::env::var_os("DISTILLCW_TRACE").is_some() {
            let w: Vec<String> = self.heard_words(over).iter().map(|k| format!("{}({:.2})", k.text, k.conf)).collect();
            eprintln!("{t:7.1} no call: {}", w.join(" "));
        }
        if let Some(Advice::Partial(k)) = advice {
            self.roundlog(w, t, listen_from, "partial", Some(&k), None);
            let frag = k.text;
            self.stats.partials += 1;
            self.asked_partial = true;
            let end = self.send(w, &format!("{frag}?"), t);
            w.call_round(end, Some(&frag));
        } else {
            self.stats.agn += 1;
            self.roundlog(w, t, listen_from, "agn", None, None);
            if env_flag("DISTILLCW_AGNTRACE") {
                let heard: Vec<String> = self.heard_words(over).iter().map(|k| format!("{}({:.0}%,{:.0}Hz)", k.text, k.conf * 100.0, k.f)).collect();
                let truth: Vec<String> = w
                    .txs
                    .iter()
                    .filter(|x| !x.who.is_empty() && x.t1 >= listen_from && x.t0 <= t)
                    .map(|x| format!("{:?} {:.0}Hz snr {:.0} {:.1}-{:.1}", x.text, x.f, x.snr, x.t0 - listen_from, x.t1 - listen_from))
                    .collect();
                eprintln!("AGNTRACE {t:.1} heard [{}] | truth [{}]", heard.join(" "), truth.join("; "));
            }
            let end = self.send(w, "AGN?", t);
            w.call_round(end, None);
        }
    }

    fn decide_exchange(&mut self, w: &mut World, t: f64) {
        let over = self.burst_over(t);
        let heard: Vec<&Token> =
            self.heard_words(over == Some(true))
                .into_iter()
                .filter(|k| self.lock_f.is_none_or(|f| (k.f - f).abs() <= 75.0) && !self.picker.near_run(k.f))
                .collect();
        // our call copied back as sent: it confirms it (a garbled copy of it beside does not
        // count against that)
        // ... unless a call 1-2 off it was copied as often and at least as surely ("VK7LE"
        // three times at 100% beside one "VK7L" at 71%)
        let near_all: Vec<&&Token> = heard
            .iter()
            .filter(|k| is_call(&k.text, &self.my) && k.text != self.sent && edit_distance(&k.text, &self.sent) <= 2)
            .collect();
        let best = |v: &Vec<&&Token>, f: &dyn Fn(&Token) -> bool| -> (usize, f32) {
            let m: Vec<&&&Token> = v.iter().filter(|k| f(k)).collect();
            (m.len(), m.iter().map(|k| k.conf).fold(0.0, f32::max))
        };
        let all_heard: Vec<&Token> = heard.to_vec();
        let ex: Vec<&&Token> = all_heard.iter().filter(|k| k.text == self.sent).collect();
        let (n_ex, c_ex) = best(&ex, &|_| true);
        let near_best = near_all.iter().map(|k| {
            let same: Vec<&&&Token> = near_all.iter().filter(|j| j.text == k.text).collect();
            (same.len(), same.iter().map(|j| j.conf).fold(0.0, f32::max))
        }).max_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        // our call inside a longer copy ("AVK7WWNN" beside "VK7W" when VK7WW sent its call
        // back): it may be its call with a character more, so ours is not confirmed
        let extended = heard.iter().any(|k| k.text != self.sent && k.text.contains(self.sent.as_str()) && self.lock_f.is_none_or(|f| (k.f - f).abs() <= 30.0));
        let exact = !extended && n_ex > 0 && near_best.is_none_or(|(n, c)| n_ex > n || (n_ex == n && c_ex >= c));
        // a call 1-2 characters off what we sent, copied at least half sure, is the station
        // sending its call back; others are tail-enders
        let near: Vec<&&Token> = heard
            .iter()
            .filter(|k| is_call(&k.text, &self.my) && k.text != self.sent && k.conf >= 0.5 && edit_distance(&k.text, &self.sent) <= 2)
            .collect();
        // the best reading of it: copied most often, then the surest
        let best: Option<&&Token> = if exact {
            None
        } else {
            // (a reading that is no contact's call is a miscopy: ours is sent again instead)
            near.iter()
                .filter(|k| self.picker.valid.is_none_or(|v| v(&k.text)))
                .max_by(|a, b| {
                    let n = |k: &&&Token| near.iter().filter(|j| j.text == k.text).count();
                    n(a).cmp(&n(b)).then(a.conf.total_cmp(&b.conf))
                })
                .copied()
        };
        let corr: Option<String> = best.map(|k| k.text.clone());
        let corr_conf = best.map_or(0.0, |k| k.conf);
        // the QSO needs the report ("R" or "TU" alone come before "5NN" in "R 5NN", "TU 5NN";
        // closing on them cuts the caller off), or "TU" alone once it had to correct us
        // The report is a formality (user, 2026-12-13): a garbled one ("55ESES", "NN") from the
        // station worked counts as well (DISTILLCW_LOOSE_REPORT=1)
        let garbled_report = |w: &str| w.chars().all(|c| "5NESIHT9U".contains(c));
        let loose = env_flag("DISTILLCW_LOOSE_REPORT");
        let lock_f = self.lock_f;
        let is_report = |k: &Token| {
            let w = k.text.as_str();
            REPORT.contains(&w)
                || (loose
                    && lock_f.is_none_or(|f| (k.f - f).abs() <= 30.0)
                    && w.len() >= 2
                    && garbled_report(w)
                    && w.chars().any(|c| "5N9".contains(c)))
        };
        // once it had to correct us, a station sent its call right answers "TU" alone: a report
        // then comes with its call sent back again, the call perhaps lost ("JK1JH 5NN" copied
        // "H 5NN" after we sent JU1JH), so it confirms nothing (DISTILLCW_TU_AFTER_CORR=0: off)
        let tu_only = self.contest.is_none() && self.corrected > 0 && std::env::var("DISTILLCW_TU_AFTER_CORR").map_or(true, |v| v != "0");
        let got_exch = if tu_only {
            heard.iter().any(|k| k.text == "TU") && !heard.iter().any(|k| is_report(k))
        } else {
            heard.iter().any(|k| is_report(k) || (self.corrected > 0 && k.text == "TU"))
        };
        // DISTILLCW_EARLY_EXCH=1: the report (or "TU" alone after a correction) still being
        // copied on the station's channel, now quiet, closes the QSO without waiting for the
        // decoder to end the word. A call sent back before it is judged on whole words, as
        // with a report already ended (`unread` below; a bust in 4 of 30 runs without that).
        let early_tok: Vec<Token> = if env_flag("DISTILLCW_EARLY_EXCH") && !got_exch {
            self.quiet_pending
                .iter()
                .filter(|k| {
                    let on = self.lock_f.is_none_or(|f| (k.f - f).abs() <= 30.0) && k.t_end >= self.listen_from;
                    let w = k.text.as_str();
                    on && if tu_only { w == "TU" && !heard.iter().any(|k| is_report(k)) } else { REPORT.contains(&w) || (self.corrected > 0 && w == "TU") }
                })
                .cloned()
                .collect()
        } else {
            vec![]
        };
        let early = !early_tok.is_empty();
        let got_exch = got_exch || early;
        // contest: the state, from this over (near the station) and the QSO's earlier ones; the
        // QSO needs it with the report, or alone after "ST?"
        let st_now: Vec<(String, f32)> = heard
            .iter()
            .filter(|k| contest::STATES.contains(&k.text.as_str()) && self.lock_f.is_none_or(|f| (k.f - f).abs() <= 30.0))
            // "DE" before a call is "this is", not Delaware
            .filter(|k| {
                k.text != "DE"
                    || !heard.iter().any(|j| is_call(&j.text, &self.my) && j.t_end > k.t_end && j.t_end - k.t_end < 3.0 && (j.f - k.f).abs() <= 30.0)
            })
            .map(|k| (k.text.clone(), k.conf))
            .collect();
        let state = if self.contest.is_some() { vote(self.qso_states.iter().chain(&st_now)) } else { None };
        // The state with the report; the report is always 5NN, so a garbled one on the station
        // ("F5NN IA IA") will do, as by ear; or the state twice, or after "ST?". A lone
        // two-letter word is not enough: noise decodes into "TN" or "ND" now and then.
        let n_state = self.qso_states.iter().chain(&st_now).filter(|x| Some(&x.0) == state.as_ref()).count();
        let report_like = got_exch
            || self.pre_report
            || heard.iter().any(|k| {
                let w = k.text.as_str();
                self.lock_f.is_none_or(|f| (k.f - f).abs() <= 30.0) && w.len() >= 2 && garbled_report(w) && w.chars().any(|c| "5N9".contains(c))
            });
        // Confirmed: a state from the dictionary (`contest::STATES`) that fits the call's area
        // (`contest::fits_call`) with the report or after "ST?", or the same state twice (a
        // station living outside its call area). Else "ST?", three times at most; then the
        // state copied most often is logged, if there is one.
        let fits = state.as_deref().is_some_and(|s| contest::fits_call(&self.sent, s));
        // a state outside the call's area copied surely with the report itself ("5NN NY" from a
        // W4) is taken too: a moved station, not a miscopy
        let state_conf = self.qso_states.iter().chain(&st_now).filter(|x| Some(&x.0) == state.as_ref()).map(|x| x.1).fold(0.0f32, f32::max);
        let sure = state_conf >= env_f("DISTILLCW_STATE_SURE", STATE_SURE as f64) as f32 && got_exch;
        let confirmed = state.is_some() && (n_state >= 2 || (fits && (report_like || self.st_asks > 0)) || sure);
        // (after its exchange came first, its acknowledgement of ours is still needed)
        // ("TU", "R": anything else may be its call sent back, correcting ours)
        let acked = !self.pre_report
            || heard.iter().any(|k| self.lock_f.is_none_or(|f| (k.f - f).abs() <= 30.0) && ["TU", "R", "RR", "QSL"].contains(&k.text.as_str()));
        // or its exchange once more and nothing else: it has no correction to make
        let again = st_now.iter().any(|x| Some(&x.0) == state.as_ref())
            && heard.iter().filter(|k| self.lock_f.is_none_or(|f| (k.f - f).abs() <= 30.0)).all(|k| {
                let w = k.text.as_str();
                contest::STATES.contains(&w) || REPORT.contains(&w) || EXCH.contains(&w)
            });
        let acked = acked || again;
        let got_full = if self.contest.is_some() { (confirmed || (state.is_some() && self.st_asks >= ST_ASKS)) && acked } else { got_exch };
        let early = early && corr.is_none();
        // a call-like word near ours came back with the report but could not be read (unsure,
        // or 3 off: "JI4LT 5NN" copied "2I4LT 5NN" after we sent JI4R): send ours again to
        // hear it once more. A garbled "5NN" ("55ESES") is too far off ours to count.
        let report_end = heard.iter().filter(|k| is_report(k)).map(|k| k.t_end).chain(early_tok.iter().map(|k| k.t_end)).fold(f64::INFINITY, f64::min);
        // Also a fragment before the report that is no garbled "5NN" ("ZL 5DI 5NN" after we sent
        // ZL6D: ZL6DI was sending its call back).
        let report_start = heard.iter().filter(|k| is_report(k)).map(|k| k.start()).chain(early_tok.iter().map(|k| k.start())).fold(f64::INFINITY, f64::min);
        let unread = extended || !exact
            && heard.iter().any(|k| {
                let w = k.text.as_str();
                let on_station = self.lock_f.is_none_or(|f| (k.f - f).abs() <= 30.0);
                let call_like = w.chars().any(|c| c.is_ascii_digit())
                    && w.chars().any(|c| c.is_ascii_alphabetic())
                    && edit_distance(w, &self.sent) <= 3
                    && k.t_first <= report_end + 0.3;
                // (contest: a state is the exchange, never a fragment of a call)
                let fragment = w.len() >= 2 && !garbled_report(w) && k.t_end <= report_start + 0.2 && !(self.contest.is_some() && contest::STATES.contains(&w));
                k.text != self.sent && !EXCH.contains(&w) && w != "DE" && on_station && (call_like || fragment)
            });
        // contest: an exchange with a call near ours before it is read the same way
        let by_unread = corr.is_none() && (got_exch || (self.contest.is_some() && got_full)) && unread;
        let heard_t = heard.iter().map(|k| format!("{}({:.0}% {:.0}Hz {:.2}-{:.2})", k.text, k.conf * 100.0, k.f, k.start(), k.t_end)).collect::<Vec<_>>().join(" ");
        let heard_s = heard.iter().map(|k| format!("{}({:.0}%)", k.text, k.conf * 100.0)).collect::<Vec<_>>().join(" ");
        let corr = corr.or_else(|| by_unread.then(|| self.sent.clone()));
        if over != Some(true) && !early && !(got_full && corr.is_none() && t - self.last_arrival >= 0.3) {
            if over.is_none() {
                self.retry(w, t);
            }
            return;
        }
        if let (Some(c), Some(sure)) = (corr.as_ref(), self.shortcut) {
            // it sent its call back with the report and we read it for sure: log it, close
            // with "<call> TU <MY>" ("JL1NII 599" -> "JL1NIE 599" -> "JL1NIE TU XX9DX")
            if !by_unread && got_exch && corr_conf >= sure && self.contest.is_none() {
                self.stats.corrections += 1;
                self.stats.shortcuts += 1;
                let ok = self.answering.as_deref() == Some(c.as_str());
                if let Some(a) = self.answering.clone() {
                    w.mark_worked(&a, t);
                }
                let dupe = self.log.iter().any(|q| q.ok && q.call == *c);
                if ok {
                    self.stats.qsos += 1;
                    self.stats.dupes += dupe as usize;
                } else {
                    self.stats.busts += 1;
                }
                self.log.push(Qso { t, call: c.clone(), ok, f: self.lock_f.unwrap_or(0.0), answered: self.answering.clone(), sent: self.sent.clone(), exch: String::new(), exch_ok: true, dupe });
                self.since_id = 0;
                let msg = format!("{c} TU {}", self.my);
                let end = self.send(w, &msg, t);
                w.call_round(end, None);
                self.state = State::Calls;
                return;
            }
        }
        self.qso_states.extend(st_now.iter().cloned());
        if let Some(c) = corr {
            // not logged yet: send the call as now copied, until it answers "TU"
            if self.corrected >= 3 {
                self.stats.agn += 1;
                let end = self.send(w, "AGN?", t);
                w.call_round(end, None);
                self.state = State::Calls;
                return;
            }
            self.stats.corrections += 1;
            let needless = self.answer_kind == Answer::Ok && self.answering.as_deref() == Some(self.sent.as_str());
            self.stats.needless += needless as usize;
            self.corrections.push(Correction {
                t,
                from: self.sent.clone(),
                to: c.clone(),
                needless,
                unread: by_unread,
                who: self.answering.clone(),
                heard: heard_s,
            });
            self.corrected += 1;
            self.retries = 0;
            self.sent = c;
            let msg = self.exch_msg(&self.sent);
            let end = self.send(w, &msg, t);
            (self.answer_kind, self.answering) = w.answer(&self.sent.clone(), end);
            return;
        }
        if got_full {
            let ok = self.answering.as_deref() == Some(self.sent.as_str()) && self.answer_kind == Answer::Ok;
            // contest: the state logged against the one the station sent
            let exch = state.clone().unwrap_or_default();
            let exch_ok = self.contest.is_none() || self.answering.as_deref().and_then(|a| w.qth_of(a)) == Some(exch.as_str());
            if let Some(a) = self.answering.clone() {
                w.mark_worked(&a, t);
            }
            let dupe = self.log.iter().any(|q| q.ok && q.call == self.sent);
            if ok {
                self.stats.qsos += 1;
                self.stats.dupes += dupe as usize;
                if !exch_ok {
                    self.stats.exch_wrong += 1;
                }
            } else {
                self.stats.busts += 1;
            }
            if !ok && env_flag("DISTILLCW_BUSTTRACE") {
                eprintln!("BUSTTRACE {t:.1} sent {} answering {:?} kind {:?} heard [{}]", self.sent, self.answering, self.answer_kind, heard_t);
            }
            self.log.push(Qso { t, call: self.sent.clone(), ok, f: self.lock_f.unwrap_or(0.0), answered: self.answering.clone(), sent: self.sent.clone(), exch, exch_ok, dupe });
            // "TU"; our call every 3-5 QSOs, and after a correction ("TU <MY>": on to the next)
            self.since_id += 1;
            let msg = if self.corrected > 0 || self.since_id >= self.id_every {
                self.since_id = 0;
                self.id_every = 3 + (t * 7.0) as usize % 3; // 3-5, varied without another RNG
                // contest: "TEST" after our call, so a station tuning by knows it is a contest
                if self.contest.is_some() { format!("TU {} TEST", self.my) } else { format!("TU {}", self.my) }
            } else {
                "TU".to_string()
            };
            let end = self.send(w, &msg, t);
            w.call_round(end, None);
            self.state = State::Calls;
            return;
        }
        // contest: the report came, the state is not confirmed: ask for it (ST_ASKS times at
        // most; then, with no state at all, the station is let go and calls again)
        if self.contest.is_some() && (got_exch || report_like || self.st_asks > 0) && !confirmed {
            if self.st_asks < ST_ASKS {
                self.st_asks += 1;
                self.stats.st_asks += 1;
                let end = self.send(w, "ST?", t);
                if let Some(a) = self.answering.clone() {
                    w.send_state(&a, end);
                }
            } else {
                self.stats.exch_lost += 1;
                self.stats.agn += 1;
                let end = self.send(w, "AGN?", t);
                w.call_round(end, None);
                self.state = State::Calls;
            }
            return;
        }
        self.retry(w, t);
    }

    fn retry(&mut self, w: &mut World, t: f64) {
        if self.retries < 1 {
            self.retries += 1;
            let msg = self.exch_msg(&self.sent);
            let end = self.send(w, &msg, t);
            (self.answer_kind, self.answering) = w.answer(&self.sent.clone(), end);
        } else {
            self.stats.agn += 1;
            if env_flag("DISTILLCW_AGNTRACE") {
                let heard: Vec<String> = self.heard_words(true).iter().map(|k| format!("{}({:.0}%,{:.0}Hz)", k.text, k.conf * 100.0, k.f)).collect();
                let truth: Vec<String> = w
                    .txs
                    .iter()
                    .filter(|x| !x.who.is_empty() && x.t1 >= self.listen_from && x.t0 <= t)
                    .map(|x| format!("{:?} {:.0}Hz snr {:.0} {:.1}-{:.1}", x.text, x.f, x.snr, x.t0 - self.listen_from, x.t1 - self.listen_from))
                    .collect();
                eprintln!("AGNRETRY {t:.1} sent {} heard [{}] | truth [{}]", self.sent, heard.join(" "), truth.join("; "));
            }
            let end = self.send(w, "AGN?", t);
            w.call_round(end, None);
            self.state = State::Calls;
        }
    }
}

/// A partial call with 2 characters or more in a row in `call` (user, 2026-12-21: a station
/// answers a partial when two or more characters agree with its call).
fn partial_fits(call: &str, frag: &str) -> bool {
    let f: Vec<char> = frag.chars().collect();
    f.windows(2).any(|w| call.contains(&w.iter().collect::<String>()))
}

/// Contest: a state copied at least this sure needs no other check (outside the call area).
const STATE_SURE: f32 = 0.9;

/// Contest: "ST?" sent at most this many times in a QSO.
const ST_ASKS: usize = 3;

/// The state copied most often, then the surest.
fn vote<'a>(v: impl Iterator<Item = &'a (String, f32)>) -> Option<String> {
    let mut m: BTreeMap<&str, (usize, f32)> = BTreeMap::new();
    for (s, c) in v {
        let e = m.entry(s.as_str()).or_insert((0, 0.0));
        e.0 += 1;
        e.1 = e.1.max(*c);
    }
    m.into_iter().max_by(|a, b| a.1.0.cmp(&b.1.0).then(a.1.1.total_cmp(&b.1.1)).then(b.0.cmp(a.0))).map(|(s, _)| s.to_string())
}

// ------------------------------------------------------------------ the demo
pub struct Demo {
    pub world: World,
    pub op: Operator,
    /// when set, every word the decoder copied (read as the operator reads it), for scoring
    pub copied: Option<Vec<Token>>,
    ears: Listener,
    t: f64,
    /// contest, single mode: the whole passband decoded beside the single decoder, as a runner
    /// hears the band around him (or watches a skimmer): which other stations run where
    /// (`Picker::runs`). DISTILLCW_SCAN=0: off
    scan: Option<Scan>,
    /// the receiver audio of the last block (`audio`), for `scan`
    last_rx: Vec<f32>,
    runs: RunFinder,
}

/// A caller the band skimmer copied is answered when his call is this sure.
const SCAN_CONF: f32 = 0.7;

/// The band skimmer beside the single decoder (`Demo::scan`).
struct Scan {
    e: Engine,
    ears: Listener,
}

/// Where stations that are no contact for us run, from what was copied on the band (by the
/// skimmer or by ear): a pitch where both a CQ or TEST and such a call (90% sure, 4 characters
/// or more) were copied within 30 s. The app and the human model use the same rule.
#[derive(Default)]
struct RunFinder {
    /// (pitch, last CQ or TEST, last call that is no contact)
    seen: Vec<(f64, f64, f64)>,
}

impl RunFinder {
    fn feed(&mut self, words: &[Token], my: &str, picker: &mut Picker) {
        for k in words {
            let cq = k.text == "CQ" || k.text == "TEST";
            let other = is_call(&k.text, my) && k.text.len() >= 4 && k.conf >= 0.9 && !contest::wve_prefix(&k.text);
            if !cq && !other {
                continue;
            }
            let i = match self.seen.iter().position(|s| (s.0 - k.f).abs() <= 20.0) {
                Some(i) => i,
                None => {
                    self.seen.push((k.f, -1.0, -1.0));
                    self.seen.len() - 1
                }
            };
            let s = &mut self.seen[i];
            s.0 = k.f;
            if cq {
                s.1 = k.t_end;
            } else {
                s.2 = k.t_end;
            }
            if s.1 > 0.0 && s.2 > 0.0 && (s.1 - s.2).abs() <= 30.0 {
                picker.mark_run(k.f, k.t_end);
            }
        }
    }
}

impl Demo {
    /// `rate`: new callers a minute; `backlog`: stations already waiting at the first CQ.
    /// `wpm`: our own speed (qsosim: 25).
    pub fn new(seed: u64, my: &str, wpm: f64, rate: f64, backlog: usize, max_callers: usize, calls: Vec<String>, pitch: Pitch) -> Self {
        Self::with_contest(seed, my, wpm, rate, backlog, max_callers, calls, pitch, None)
    }

    /// The same, as a contest run (see `contest`).
    #[allow(clippy::too_many_arguments)]
    pub fn with_contest(seed: u64, my: &str, wpm: f64, rate: f64, backlog: usize, max_callers: usize, calls: Vec<String>, pitch: Pitch, contest: Option<Contest>) -> Self {
        let mut op = Operator::new(my, wpm);
        if contest.is_some() {
            op.picker.valid = Some(contest::is_wve);
        }
        op.contest = contest.clone();
        let mut ears = Listener::default();
        ears.extra = op.extra_words();
        Self {
            world: World::with_contest(seed, my, rate, backlog, max_callers, calls, pitch, contest),
            op,
            copied: None,
            ears,
            t: 0.0,
            scan: None,
            last_rx: vec![],
            runs: RunFinder::default(),
        }
    }

    /// Advance 0.1 s: returns the receiver audio (feed it to the engine, then call `listen`)
    /// and our sidetone.
    pub fn audio(&mut self) -> (Vec<f32>, Vec<f32>) {
        self.t = ((self.t + 0.1) * 10.0).round() / 10.0;
        let (rx, side) = self.world.advance(self.t);
        self.last_rx.clone_from(&rx);
        (rx, side)
    }

    /// Contest, single mode: decode the whole passband too and mark where stations that are no
    /// contact for us run (`RunFinder`).
    /// What it copied of stations that may be calling us, away from the single decoder's own:
    /// contacts' calls, copied well, on no other station's run frequency.
    fn scan_band(&mut self, e: &Engine) -> Result<Vec<Token>, crate::decoder::Error> {
        let Some(valid) = self.op.picker.valid else { return Ok(vec![]) };
        if std::env::var("DISTILLCW_SCAN").is_ok_and(|v| v == "0") || e.mode != crate::engine::Mode::Single {
            return Ok(vec![]);
        }
        let my = self.op.my.clone();
        let calls = self.op.state == State::Calls;
        let sc = self.scan.get_or_insert_with(|| {
            let mut ears = Listener::default();
            ears.extra = self.op.extra_words();
            Scan { e: Engine::new(e.model(), e.cfg.clone()), ears }
        });
        sc.e.push(&self.last_rx)?;
        sc.e.wf_rows.clear();
        sc.ears.deaf.clone_from(&self.ears.deaf);
        // (words end early as the single decoder's do, while we wait for calls)
        if self.ears.quiet.is_some() {
            sc.ears.quiet = Some(calls);
        }
        let h = sc.ears.take(&mut sc.e, &my);
        self.runs.feed(&h.words, &my, &mut self.op.picker);
        if !calls {
            return Ok(vec![]);
        }
        let own = e.channels.first().map(|c| c.f);
        let extra = self.op.extra_words();
        Ok(h.words
            .iter()
            .flat_map(|k| split_runon(k, &my, extra))
            .filter(|k| k.conf >= SCAN_CONF && k.text.len() >= 4 && is_call(&k.text, &my) && valid(&k.text) && !self.op.picker.near_run(k.f) && own.is_none_or(|f| (f - k.f).abs() > 30.0))
            .map(|k| Token { ch: None, ..k })
            .collect())
    }

    /// The operator reads what the engine decoded and acts.
    /// Perfect copy: every word 0.3 s after it ends (the protocol's upper bound).
    pub fn listen_oracle(&mut self) {
        // DISTILLCW_ORACLE_LATENCY=S: a slower operator (a human's reaction), default 0.3 s
        self.op.latency = std::env::var("DISTILLCW_ORACLE_LATENCY").ok().and_then(|v| v.parse().ok()).unwrap_or(0.3);
        // DISTILLCW_ORACLE_DELAY=S: each word reaches the operator S after it ends (default 0.3 s;
        // a human needs the word gap to hear that a call has ended, then reacts)
        let delay: f64 = std::env::var("DISTILLCW_ORACLE_DELAY").ok().and_then(|v| v.parse().ok()).unwrap_or(0.3);
        // DISTILLCW_HUMAN=T,SEP,CAP,MISS: copy each character as a human would (`Human`)
        let human = std::env::var("DISTILLCW_HUMAN").ok().and_then(|v| Human::parse(&v));
        let t = self.t;
        let mut toks = vec![];
        // DISTILLCW_ORACLE_MASK="HZ,DB": a word is lost when another station overlaps it in time
        // within HZ of its pitch and no more than DB under it (no ear can tell them apart:
        // not even by the beat note)
        let mask: Option<(f64, f64)> = std::env::var("DISTILLCW_ORACLE_MASK").ok().and_then(|v| {
            let (a, b) = v.split_once(',')?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        });
        let others: Vec<(usize, f64, f64, f64, f64)> =
            self.world.txs.iter().enumerate().filter(|(_, x)| !x.who.is_empty()).map(|(i, x)| (i, x.t0, x.t1, x.f, x.snr)).collect();
        // our receiver is muted from our first element to the break-in delay after the last:
        // a word that overlaps that is not heard, by the ideal operator or the human either
        let deaf: Vec<(f64, f64)> = if rx_during_tx() { vec![] } else { self.op.sends.iter().map(|s| (s.t, s.t1 + break_in_s())).collect() };
        // other stations' traffic (the contest's other run stations and their callers) is heard
        // too inside the receiver's passband (500 Hz around our pitch), unless
        // DISTILLCW_ORACLE_OTHERS=0 (as before 2026-12-22: the operator heard only its callers)
        let pitch = self.world.pitch.center;
        let others_heard = std::env::var("DISTILLCW_ORACLE_OTHERS").map_or(true, |v| v != "0");
        for (i, tx) in self.world.txs.iter_mut().enumerate().filter(|(_, x)| !x.who.is_empty() && (!is_qrm(&x.who) || (others_heard && (x.f - pitch).abs() <= 250.0))) {
            let words: Vec<&str> = tx.text.split_whitespace().collect();
            while tx.seen < tx.word_ends.len() && tx.word_ends[tx.seen] + delay <= t {
                let w0 = if tx.seen == 0 { tx.t0 } else { tx.word_ends[tx.seen - 1] };
                let w1 = tx.word_ends[tx.seen];
                let lost = mask.is_some_and(|(hz, db)| {
                    others.iter().any(|&(j, a, b, f, snr)| j != i && a < w1 && b > w0 && (f - tx.f).abs() < hz && snr > tx.snr - db)
                }) || deaf.iter().any(|&(a, b)| a < w1 && b > w0);
                if !lost {
                    toks.push(Token { text: words[tx.seen].into(), t_first: tx.t0, t_end: w1, conf: 1.0, f: tx.f, level: tx.snr, ch: None, open: false });
                }
                tx.seen += 1;
            }
        }
        if let Some(h) = human {
            toks = toks.into_iter().filter_map(|k| self.world.hear(&h, k)).collect();
        }
        if self.op.picker.valid.is_some() {
            let my = self.op.my.clone();
            self.runs.feed(&toks, &my, &mut self.op.picker);
        }
        let chars: Vec<f64> = toks.iter().flat_map(|k| [k.t_first, k.t_end]).collect();
        self.op.step(&mut self.world, t, toks, &chars);
    }

    pub fn listen(&mut self, e: &mut Engine) -> Result<(), crate::decoder::Error> {
        // our transmission just ended: fresh decoders for the calls that follow
        // (the decoders go on as they were: what we do is no business of theirs)
        if self.op.tx_end > self.t - 0.1 && self.op.tx_end <= self.t {
            // single mode: keep the station we are working; otherwise let go, so that the
            // first caller to appear after our CQ or TU gets the decoder
            if e.mode == crate::engine::Mode::Single {
                if self.op.state == State::Exchange {
                    e.single_hold();
                } else {
                    // lock onto who calls now, not onto what the detector's 1.5 s look still
                    // holds from before (a station that stopped when we began sending)
                    e.single_next(0.0, 1.5);
                }
            }
        }
        // and while we send to him, not only once we have: he has been silent since his call, and a
        // channel without a signal for `single_release` (5 s) is let go
        if e.mode == crate::engine::Mode::Single && self.op.state == State::Exchange && self.op.tx_end > self.t {
            e.single_hold();
        }
        let my = self.op.my.clone();
        // While we wait for calls, a word also ends once its channel has been quiet for 3 dits
        // (not only after WORD_GAP of decoded audio): we answer 0.6 s sooner, +7 QSO/h in the
        // pileup demo (60 seeds, 0 busted; 2026-12-17). Not in the exchange: a call sent back
        // must be heard whole (a quiet end cut "PY4ASY" sent back to "PY4A", which then
        // confirmed the "PY4A" we had sent: busted). DISTILLCW_QUIET_CALLS=0: off.
        if std::env::var("DISTILLCW_QUIET_CALLS").map_or(true, |v| v != "0") {
            self.ears.quiet = Some(self.op.state == State::Calls);
        }
        // what is decoded while we send is our own sidetone, never a caller (we heard ourselves
        // "W3F?" and logged W3F): the operator drops every character of it
        self.ears.deaf = self.op.sends.iter().rev().take(4).map(|s| (s.t, s.t1 + break_in_s())).collect();
        let h = self.ears.take(e, &my);
        let scanned = self.scan_band(e)?;
        // contest, single mode, waiting for callers: the station the decoder locked onto sends
        // a call that is no contact for us (a JA station: not W/VE) or CQ/TEST, so it is another
        // run station, not a caller, or it sits on such a station's run frequency (`scan_band`):
        // leave it and lock onto the next station (DISTILLCW_NOT_OURS=0: off)
        if self.world.contest.is_some()
            && e.mode == crate::engine::Mode::Single
            && self.op.state == State::Calls
            && std::env::var("DISTILLCW_NOT_OURS").map_or(true, |v| v != "0")
        {
            let cur = e.channels.first().filter(|c| !c.pinned).map(|c| c.id);
            let runner = |k: &Token| k.ch == cur && (k.text == "CQ" || k.text == "TEST" || (is_call(&k.text, &my) && k.text.len() >= 4 && !contest::wve_prefix(&k.text) && k.conf >= 0.9));
            let on_run = e.channels.first().filter(|c| !c.pinned).is_some_and(|c| self.op.picker.near_run(c.f));
            if cur.is_some() && (on_run || h.words.iter().chain(h.pending.iter()).any(runner)) {
                e.single_next(120.0, 0.0);
            }
        }
        if let Some(c) = self.copied.as_mut() {
            let extra = self.op.extra_words();
            c.extend(h.words.iter().flat_map(|k| split_runon(k, &my, extra)));
        }
        self.op.pending = h.pending.clone();
        self.op.quiet_pending = h.quiet_pending.clone();
        self.op.picker.pending = h.pending;
        let (mut words, mut chars) = (h.words, h.chars);
        chars.extend(scanned.iter().map(|k| k.t_end));
        words.extend(scanned);
        let waiting = self.op.state == State::Calls;
        self.op.step(&mut self.world, self.t, words, &chars);
        // we answer a caller the skimmer copied: the single decoder goes to him while we send
        if let (true, State::Exchange, Some(f)) = (waiting && self.scan.is_some(), self.op.state, self.op.lock_f) {
            if e.channels.first().is_none_or(|c| (c.f - f).abs() > 30.0) {
                e.single_next(0.0, 0.0);
                e.open(f, false)?;
            }
        }
        Ok(())
    }

    pub fn t(&self) -> f64 {
        self.t
    }

    /// How the picker finds where a round of calls begins.
    pub fn set_rounds(&mut self, r: Rounds) {
        self.op.picker.rounds = r;
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_station_does_not_send_twice_at_once() {
        // nobody answers a call no one has: a few of three callers go again
        for seed in 0..40 {
            let mut w = World::new(seed, "JL1NIE", 0.0, 3, 5, vec![], Pitch::pileup());
            w.update_pool(0.0);
            w.answer("ZZ9ZZZ", 1.0);
            let who: Vec<&String> = w.txs.iter().filter(|x| !x.who.is_empty()).map(|x| &x.who).collect();
            let one: HashSet<&&String> = who.iter().collect();
            assert_eq!(one.len(), who.len(), "seed {seed}: {who:?}");
        }
    }

    #[test]
    fn a_station_that_called_waits_for_our_answer() {
        for seed in 0..20 {
            let mut w = World::new(seed, "JL1NIE", 0.0, 1, 1, vec![], Pitch::pileup());
            w.update_pool(0.0);
            let call = w.pool[0].call.clone();
            w.transmit(0, &call, 1.0);
            w.pool[0].leave = 5.0; // his patience ends while we send his call
            assert_eq!(w.answer(&call, 8.0), (Answer::Ok, Some(call)), "seed {seed}");
        }
    }

    #[test]
    fn runon_copy_is_read_into_words() {
        let tok = |t: &str| super::Token { text: t.into(), t_first: 0.0, t_end: 1.0, conf: 1.0, f: 700.0, level: 0.0, ch: None, open: false };
        let read = |t: &str| super::split_runon(&tok(t), "XX9DX", &[]).into_iter().map(|k| k.text).collect::<Vec<_>>().join(" ");
        assert_eq!(read("5NNTU"), "5NN TU");
        assert_eq!(read("HL3ANF5NN"), "HL3ANF 5NN");
        assert_eq!(read("BH1RNNBH1RNN"), "BH1RNN BH1RNN");
        assert_eq!(read("XX9DX5NN"), "XX9DX 5NN");
        assert_eq!(read("R2UD"), "R2UD"); // a call stays whole
        assert_eq!(read("JA1ABC"), "JA1ABC");
        assert_eq!(read("QXZQXZ"), "QXZQXZ"); // nothing to read it into
    }

    use super::*;

    #[test]
    fn calls_and_fragments() {
        assert!(partial_fits("AG6QMX", "J6QM") && partial_fits("KU0ZK", "0Z") && partial_fits("KN4JS", "JN4") && !partial_fits("WD0XZV", "KN4") && !partial_fits("KU0ZK", "Z"));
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
    fn callers_at_once_stay_in_range() {
        for contest in [None, Some(Contest::default())] {
            // one waiting, no arrivals: new ones come as needed
            let mut w = World::with_contest(3, "JL1NIE", 0.0, 1, 3, vec![], Pitch::single(), contest);
            w.set_callers(2, 5);
            let mut seen = HashSet::new();
            for k in 0..100 {
                w.call_round(10.0 * k as f64, None);
                seen.insert(w.last_cycle.len());
            }
            assert!(seen.iter().all(|n| (2..=5).contains(n)) && seen.contains(&2) && seen.contains(&5), "{seen:?}");
        }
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
