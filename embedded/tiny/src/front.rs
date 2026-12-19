//! The front end of DistillCW's single mode (port of `distillcw_core::steer` and the single
//! mode of `distillcw_core::engine`): find the station, follow it, filter it to 800 Hz.
//!
//! - [`Steer`]: mix the station at `f` to 0 Hz, linear-phase FIR low-pass of half-width `bw`
//!   (a band-pass of 2 bw around it), mix up to 800 Hz. Phase-continuous, so `f` may be
//!   retuned between blocks (AFC). The mixers rotate an f32 phasor instead of calling
//!   cos/sin per sample (no double-precision hardware on the ESP32-S3).
//! - [`Single`]: every 0.5 s a Welch spectrum of the last 1.5 s (10 Hz bins) finds peaks at
//!   least `thresh_db` over the median of `lo..hi`; a peak counts once it is seen twice. With
//!   no station, lock onto the one nearest the receiver's CW pitch when one is within
//!   `pitch_hz` of it (the operator tuned it in), else onto the strongest; with one, follow
//!   it (AFC) and let go after `release` s without it. A new lock catches up on the last 3 s,
//!   after a lead of the channel's own noise (see `lock`).
//!   [`Single::candidates`] lists the stations heard lately; [`Single::cycle`] holds the next
//!   of them up in frequency (a tap on the waterfall), [`Single::pick`] the one nearest a
//!   frequency, [`Single::pin`] any frequency;
//!   [`Single::next`] lets go and keeps off that frequency for a while (a touch on the text).
//!   A held station is still followed (AFC) but never let go of or replaced by itself.

use alloc::vec;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::f64::consts::PI;
use libm::{cos, sin};

use crate::decoder::Decoder;
use crate::ops;
use crate::FS;

pub const OUT_PITCH: f64 = 800.0;

pub struct Steer {
    pub f: f64,
    /// taps, reversed (y[i] = sum_k z[i+k] hr[k])
    hr: Vec<f32>,
    /// mixed-down input: the last taps-1 samples, then the block
    re: Vec<f32>,
    im: Vec<f32>,
    /// e^{-i ph_in} and e^{i ph_out}
    p_in: (f32, f32),
    p_out: (f32, f32),
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        sin(PI * x) / (PI * x)
    }
}

impl Steer {
    pub fn new(f: f64, bw: f64) -> Self {
        let taps = 63.max(((4.0 * FS as f64 / (2.0 * bw)) as usize) | 1);
        let m = (taps - 1) as f64;
        let mut h: Vec<f64> = (0..taps)
            .map(|n| {
                let k = n as f64 - m / 2.0;
                let w = 0.54 - 0.46 * cos(2.0 * PI * n as f64 / m);
                sinc(2.0 * bw / FS as f64 * k) * w
            })
            .collect();
        let s: f64 = h.iter().sum();
        h.iter_mut().for_each(|v| *v /= s);
        Self {
            f,
            hr: h.iter().rev().map(|&v| v as f32).collect(),
            re: vec![0.0; taps - 1],
            im: vec![0.0; taps - 1],
            p_in: (1.0, 0.0),
            p_out: (1.0, 0.0),
        }
    }

    /// Group delay of the filter, s.
    pub fn delay(&self) -> f64 {
        (self.hr.len() - 1) as f64 / 2.0 / FS as f64
    }

    /// Steer a block; appends to `out`.
    pub fn process(&mut self, x: &[f32], out: &mut Vec<f32>) {
        let taps = self.hr.len();
        let w_in = 2.0 * PI * self.f / FS as f64;
        let r_in = (cos(w_in) as f32, -sin(w_in) as f32);
        let (mut cr, mut ci) = self.p_in;
        for &v in x {
            // advance first: sample i is mixed with e^{-i(ph + w(i+1))}, as the reference
            let (a, b) = (cr * r_in.0 - ci * r_in.1, cr * r_in.1 + ci * r_in.0);
            cr = a;
            ci = b;
            self.re.push(v * cr);
            self.im.push(v * ci);
        }
        let g = 1.0 / libm::sqrtf(cr * cr + ci * ci);
        self.p_in = (cr * g, ci * g);
        let w_out = 2.0 * PI * OUT_PITCH / FS as f64;
        let r_out = (cos(w_out) as f32, sin(w_out) as f32);
        let (mut or, mut oi) = self.p_out;
        // the filter's output samples split between the two cores (each its own sums, so the
        // same numbers as one core); into buffers made here (see ops::par2)
        let n = x.len();
        let (mut fr, mut fi) = (vec![0.0f32; n], vec![0.0f32; n]);
        {
            let (pr, pi) = (ops::Shared(fr.as_mut_ptr()), ops::Shared(fi.as_mut_ptr()));
            let (re, im, hr) = (&self.re, &self.im, &self.hr);
            let half = n / 2;
            ops::par2(&move |k| {
                let (i0, i1) = if k == 0 { (0, half) } else { (half, n) };
                for i in i0..i1 {
                    // SAFETY: i < n = fr.len() = fi.len(); the jobs take disjoint i
                    unsafe {
                        *pr.get().add(i) = ops::dot(&re[i..i + taps], hr);
                        *pi.get().add(i) = ops::dot(&im[i..i + taps], hr);
                    }
                }
            });
        }
        for i in 0..n {
            let (yr, yi) = (fr[i], fi[i]);
            let (a, b) = (or * r_out.0 - oi * r_out.1, or * r_out.1 + oi * r_out.0);
            or = a;
            oi = b;
            out.push(yr * or - yi * oi);
        }
        let g = 1.0 / libm::sqrtf(or * or + oi * oi);
        self.p_out = (or * g, oi * g);
        let n = self.re.len();
        self.re.drain(..n - (taps - 1));
        self.im.drain(..n - (taps - 1));
    }
}

pub struct Config {
    pub bw: f64,
    pub lo: f64,
    pub hi: f64,
    pub thresh_db: f64,
    pub release: f64,
    pub afc: f64,
    /// the receiver's CW pitch (Hz), and how far from it a signal counts as tuned in
    pub pitch: Option<f64>,
    pub pitch_hz: f64,
    /// how long a station stays a candidate after it was last heard, s
    pub keep: f64,
    /// a station this much stronger (dB) than the one nearest the pitch is taken instead.
    /// 0 (with `strong_cq`): after our CQ, the loudest caller near our frequency, the one an
    /// operator answers. On the CQ corpus (`docs/ja/wifi_eval.md`) 10 dB lost the wanted
    /// caller to a weaker one nearer the pitch: 142 calls of 246 against 162 with 0.
    pub strong_db: f64,
    /// `strong_db` only where it belongs: within `reselect_s` after our own transmission (the
    /// callers of our CQ) and among stations within `pitch_hz` (they call near our frequency).
    /// Otherwise the operator's dial says whom we want, and the station at the pitch stays.
    pub strong_cq: bool,
    /// with a pitch, lock only onto a station within `pitch_hz` of it (the band the screen
    /// marks; the operator tunes a station into it): nothing there, nothing is decoded
    pub window_only: bool,
    /// for this long (s) after our own transmission, every detection chooses the station again
    /// (the callers start one after another; the first heard need not be the one we answer)
    pub reselect_s: f64,
    /// back on receive, decode at once on the station held before our transmission (in a QSO
    /// the other station stays put); `reselect_s` still moves to a caller found elsewhere
    pub keep_partner: bool,
    /// with `keep_partner`: the station kept is left only if it has not been found once in
    /// this long (s) back on receive (it answers some 0.3-1.5 s after we stop); once found it
    /// is never left for another during the stretch (a fade is no reason to jump to an
    /// interferer). 0: left at the first detection without it. Only a station some text was
    /// read from before our transmission is kept.
    pub partner_hold_s: f64,
    /// with `keep_partner`: keep the partner only when the last word read from it before we
    /// went back on receive hands the turn to us and expects it back (K, BK, KN, or its call
    /// alone, a caller's answer): after `TU`, `73`, `5NN` or `E E` its QSO is over and the next
    /// station may call anywhere (our CQ). The word is the one read when we are back on
    /// receive, so the decoder's tail after our key-down (`tx_tail_s`) has written it.
    pub partner_turnover: bool,
    /// choose the strongest station within `pitch_hz` of the pitch (the one most likely to be
    /// copied; callers answer a CQ within some 100 Hz), not the one nearest the pitch. The
    /// snap after a dial move still takes the nearest (the operator tuned to it).
    pub strongest: bool,
    /// back on receive, choose no station before this long (s): by then every caller has
    /// started; the catch-up still decodes from the first sample back on receive
    pub decide_after_s: f64,
    /// while choosing again after our transmission, leave the locked station only for one
    /// this much (dB) stronger than it is now (each move costs a catch-up and the start of
    /// the call). CQ corpus: 0 dB 162 calls of 246 and 379 locks, 1 dB 163 and 369, 2 dB 159.
    pub switch_db: f64,
    /// lead the decoder in with 0.5 s of the channel's noise at a lock (or a chunk of silence
    /// after our TX): models whose stacked context is longer than their training clips need it
    pub lead: bool,
    /// back on receive after our TX, start decoding at the pitch at once (no wait for the
    /// detector, so no catch-up burst); the first station found within 20 Hz just moves the
    /// channel onto it, one farther is locked onto as before (with its catch-up)
    pub rx_at_pitch: bool,
    /// how near the pitch the station found must be for the early start to go on with it
    /// (moving the channel only), Hz; farther, it is locked onto afresh with its catch-up
    pub early_keep_hz: f64,
    /// the lead again when the early start hands over to a station farther off
    pub lead_relock: bool,
    /// decode at the pitch only: the channel never moves (no AFC), no station is chosen or
    /// switched to; after our TX it starts afresh there (with `lead`)
    pub fixed: bool,
    /// how much of the new channel's past audio a lock catches up on (s, at most 3)
    pub catchup_s: f64,
    /// `strongest` compares the power each station has shown since we went back on receive
    /// (summed over the detections), not one detection's: a single look catches one station
    /// in a dah and another between characters
    pub accumulate: bool,
    /// while we transmit, the decoder runs this long (s) on the muted receiver, to finish the
    /// last characters it heard, and then rests until we are back on receive (it starts
    /// afresh then anyway): the device's CPU goes to catching up instead
    pub tx_tail_s: f64,
    /// the device this far behind the audio (s, `set_behind`): hurry. A lock catches up on
    /// the last 1 s only (not 3), and an idle reset replays nothing
    pub hurry_s: f64,
    /// this far behind (s): shed. The decoder is not fed (its text is lost) until the device
    /// has caught up below `hurry_s`; the lock and the detector go on
    pub shed_s: f64,
    /// the dial moved this far (Hz) in all since the lock: the operator went to another station
    /// (the channel's width; less, the lock follows the station)
    pub nudge: f64,
    /// the operator decides (portable operation): the channel sits where the operator put it
    /// (the pitch, or the station tapped) and follows its station only within `manual_hz` of
    /// that; it never moves to another station by itself, never catches up on past audio, and
    /// neither the device's lag nor the text read changes what is decoded. Only the dial and a
    /// tap move it. The settings above for choosing and switching stations are not used.
    pub manual: bool,
    /// with `manual`: how far (Hz) the channel may follow its station from where the operator
    /// put it (the QSO corpus's partners sit within 31 Hz of the pitch; on it 40 Hz left 1 of
    /// 386 transmissions unread, 25 Hz 19)
    pub manual_hz: f64,
    /// with `manual`: back on receive, start the decoder afresh (noise estimate kept, with the
    /// quiet lead if `lead`) instead of going on from the muted receiver's audio
    pub manual_fresh: bool,
    /// with `manual`: back on receive, let the station go and take the one nearest to where the
    /// operator put the channel at the first detection that hears one within reach: whoever
    /// answers our transmission (the next chaser of an activation), not the last one held
    pub manual_rearm: bool,
    /// with `manual`: the channel's station silent this long (s), and another sending within
    /// `manual_hz` of where the operator put the channel: the channel goes to it (the other side
    /// of a QSO heard there; the operator need not tap it). 0: off. Never farther than that.
    pub manual_follow_s: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self { bw: 50.0, lo: 400.0, hi: 1200.0, thresh_db: 6.0, release: 5.0, afc: 0.3, pitch: None, pitch_hz: 100.0, keep: 4.0, nudge: 50.0, strong_db: 0.0, strong_cq: true, window_only: true, manual: false, manual_hz: 40.0, manual_fresh: false, manual_rearm: false, manual_follow_s: 0.0, tx_tail_s: 1.5, hurry_s: 1.5, shed_s: 4.0, reselect_s: 3.0, keep_partner: false, partner_hold_s: 0.0, partner_turnover: false, strongest: false, decide_after_s: 0.0, switch_db: 1.0, accumulate: false, lead: true, rx_at_pitch: false, early_keep_hz: 20.0, lead_relock: false, fixed: false, catchup_s: 3.0 }
    }
}

const SEG: usize = 320;
/// how long the dial must be still after a move before the decoder starts at the pitch, s
const SETTLE_S: f64 = 0.3;
const HIST: usize = 3 * FS;
/// the longest stretch of receive kept for `side_decode`, samples
const ROUND_MAX: usize = 16 * FS;
/// `manual_follow_s`: how much past audio a move to the other side of a QSO reads again (s)
const MANUAL_BACK_S: f64 = 1.5;
/// `manual_follow_s`: a new station must have keyed in one of the 0.1 s spectra this many back
const FOLLOW_SEGS: usize = 4;
/// back on receive: for this long (s) a station nearer to where the operator put the channel takes
/// over from the one first taken
const RECAPTURE_S: f64 = 1.5;
/// `manual_follow_s`: not within this long (s) after our own transmission (we are in a QSO)
const FOLLOW_AFTER_TX_S: f64 = 60.0;
/// `manual_follow_s`: a new station from this far over the band's floor in 0.1 s (dB)
const FOLLOW_ON_DB: f32 = 12.0;
/// `manual_follow_s`: the channel's station keys while within this of its own level (dB)
const FOLLOW_HELD_DB: f32 = 12.0;

/// 0.5 s of white noise through a channel at `f`, at the noise level of `y` (the channel's own
/// audio, at least 1 s; else nothing): what a catch-up feeds the decoder first (see `lock`).
fn noise_lead(y: &[f32], f: f64, bw: f64) -> Vec<f32> {
    if y.len() < FS {
        return Vec::new();
    }
    // the noise: the 25th percentile of 10 ms powers (the gaps between elements)
    let mut e: Vec<f32> = y.chunks(32).map(|c| c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).collect();
    e.sort_by(|a, b| a.total_cmp(b));
    let target = e[e.len() / 4];
    let mut st = Steer::new(f, bw / 2.0);
    let mut rng = 0x2545_F491_4F6C_DD1Du64;
    let mut gauss = || {
        // sum of 12 uniforms - 6: close enough to a normal deviate
        let mut s = -6.0f32;
        for _ in 0..12 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            s += (rng >> 40) as f32 / (1u64 << 24) as f32;
        }
        s
    };
    let n: Vec<f32> = (0..FS).map(|_| gauss()).collect();
    let mut lead = Vec::with_capacity(FS);
    for b in n.chunks(320) {
        st.process(b, &mut lead);
    }
    // the second half: the filter has settled
    let lead = &lead[FS / 2..];
    let p = lead.iter().map(|v| v * v).sum::<f32>() / lead.len() as f32;
    let g = libm::sqrtf(target / p.max(1e-20));
    lead.iter().map(|v| v * g).collect()
}

/// A caller to read afterwards (`Single::side_jobs`): its frequency (Hz), strongest power and
/// the audio while it was heard (3200 Hz, the whole band).
/// Whether the channel's audio (the station alone, at 3200 Hz) still holds keying in its last
/// 0.4 s (longer than a gap between characters down to 12 wpm): 20 ms powers against the
/// midpoint (in dB) of the keying level (95th percentile) and the noise (20th).
fn keying_at_end(y: &[f32]) -> bool {
    const W: usize = FS / 50;
    let p: Vec<f32> = y.chunks_exact(W).map(|c| c.iter().map(|v| v * v).sum::<f32>() / W as f32 + 1e-20).collect();
    if p.len() < 25 {
        return true;
    }
    let mut s = p.clone();
    s.sort_by(|a, b| a.total_cmp(b));
    let (hi, lo) = (s[s.len() * 95 / 100], s[s.len() / 5]);
    let th = libm::sqrtf(hi * lo);
    p[p.len() - 20..].iter().any(|&v| v > th)
}

/// A side call is shown only if every character of it is at this confidence or above (the
/// screen draws characters below it in amber).
pub const SIDE_MIN_PROB: f32 = 0.6;

pub struct SideJob {
    pub f: f64,
    pub power: f64,
    pub audio: Vec<f32>,
    /// the station may have been keying already where the audio starts (the kept audio did
    /// not reach back far enough), or still where it ends (it was heard up to our TX)
    pub cut_start: bool,
    pub cut_end: bool,
}

/// A `SideJob` being read: `step` feeds the next 0.1 s (a model step at most, every fifth).
pub struct SideReader<'a> {
    pub f: f64,
    dec: Decoder<'a>,
    feed: Vec<f32>,
    at: usize,
    pub text: Vec<u8>,
    /// the same characters with their confidence
    pub chars: Vec<(u8, f32)>,
    cut_start: bool,
    cut_end: bool,
}

impl SideReader<'_> {
    /// The next 0.1 s; false once all is read (`text` then holds it all).
    pub fn step(&mut self) -> bool {
        let end = (self.at + 320).min(self.feed.len());
        self.dec.push(&self.feed[self.at..end]);
        self.at = end;
        for c in self.dec.chars.drain(..) {
            self.text.push(c.ch);
            self.chars.push((c.ch, c.prob));
        }
        self.at < self.feed.len()
    }

    /// The calls read, once `step` is done: the words that look like a callsign (`is_call`),
    /// every character at `min_prob` or above, and whole: a word at the start (end) of the text
    /// only if the audio cannot have cut it there. A partial call is worse than none: the
    /// operator would take it for another station.
    pub fn calls(&self, min_prob: f32) -> Vec<String> {
        self.calls_with(min_prob, self.cut_start, self.cut_end)
    }

    /// For checks: the cut flags and every word with its least confident character.
    pub fn words_debug(&self) -> String {
        let mut o = alloc::format!("cut {}{}", self.cut_start as u8, self.cut_end as u8);
        for w in self.chars.split(|c| c.0 == b' ').filter(|w| !w.is_empty()) {
            let t: String = w.iter().map(|c| c.0 as char).collect();
            let p = w.iter().map(|c| c.1).fold(1.0f32, f32::min);
            o += &alloc::format!(" {t}@{p:.2}");
        }
        o
    }

    /// `calls` with the cut flags given (for checks).
    pub fn calls_with(&self, min_prob: f32, cut_start: bool, cut_end: bool) -> Vec<String> {
        let words: Vec<&[(u8, f32)]> = self.chars.split(|c| c.0 == b' ').filter(|w| !w.is_empty()).collect();
        let n = words.len();
        words
            .iter()
            .enumerate()
            .filter(|(i, w)| {
                !(*i == 0 && cut_start) && !(*i + 1 == n && cut_end) && w.iter().all(|c| c.1 >= min_prob)
            })
            .map(|(_, w)| w.iter().map(|c| c.0 as char).collect::<String>())
            .filter(|w| is_call(w))
            .collect()
    }
}

/// Whether a word has the shape of an amateur callsign: an optional prefix and '/', then a
/// prefix of 1-3 letters and digits (one letter at least, or a digit-letter pair as 8J, 3D2),
/// a digit and a suffix of 1-4 letters, then an optional '/' and 1-3 letters or digits (/P,
/// /QRP, /7). Loose on purpose: which prefixes exist is not checked.
pub fn is_call(w: &str) -> bool {
    let parts: Vec<&str> = w.split('/').collect();
    if parts.len() > 3 || parts.iter().any(|p| p.is_empty() || !p.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())) {
        return false;
    }
    let core = |p: &str| -> bool {
        let b = p.as_bytes();
        // the last digit before a letter-only suffix of 1-4
        let Some(d) = b.iter().rposition(|c| c.is_ascii_digit()) else { return false };
        let (pre, suf) = (&b[..d], &b[d + 1..]);
        (1..=4).contains(&suf.len())
            && suf.iter().all(|c| c.is_ascii_uppercase())
            && (1..=3).contains(&pre.len())
            && pre.iter().any(|c| c.is_ascii_uppercase())
    };
    match parts.len() {
        1 => core(parts[0]),
        // CALL/P or PREFIX/CALL
        2 => (core(parts[0]) && parts[1].len() <= 3) || (core(parts[1]) && parts[0].len() <= 4),
        _ => core(parts[1]) && parts[0].len() <= 4 && parts[2].len() <= 3,
    }
}

/// One station, found and followed by itself; decoded by `dec`.
pub struct Single<'a> {
    pub cfg: Config,
    pub dec: Decoder<'a>,
    /// a receiver muted by our transmission, given the band's noise (mute.rs)
    pub mute: crate::mute::Mute,
    /// the locked station: frequency (Hz)
    pub f: Option<f64>,
    pub pinned: bool,
    steer: Steer,
    seen: f64,
    /// the last 3 s, a ring
    hist: Vec<f32>,
    n: usize,
    next_det: f64,
    prev_peaks: Vec<f64>,
    win: Vec<f32>,
    cs: Vec<f32>,
    sn: Vec<f32>,
    y: Vec<f32>,
    /// power spectra (bins kb..kb+nk) of the last 320-sample segments, newest last
    segs: VecDeque<Vec<f32>>,
    /// the last character's time (s) and the spacings between characters within words
    last_char: Option<f64>,
    /// the last character put in `out` (which the caller drains)
    last_out: u8,
    spacings: VecDeque<f64>,
    /// stations heard lately: (Hz, last heard, s)
    cands: Vec<(f64, f64)>,
    /// frequencies not to lock onto again before a time: (Hz, s)
    avoid: Vec<(f64, f64)>,
    /// no new lock before this time, s
    wait: f64,
    /// locks so far
    pub locks: usize,
    /// our own transmitter is on (`set_tx`)
    tx: bool,
    /// the sample count when we last went back to receive: nothing before it is looked at
    rx_from: usize,
    /// decoding at the pitch since the return to receive, no station found yet (`rx_at_pitch`)
    early: bool,
    /// when we went back on receive (s), for `reselect_s`
    rx_at: Option<f64>,
    /// the station held when our transmission began
    partner: Option<f64>,
    /// when our transmission began (s)
    tx_at: f64,
    /// behind by more than `hurry_s` / shedding (see `set_behind`)
    hurry: bool,
    shed: bool,
    /// the decoder's own replay count, kept while hurrying
    replay: usize,
    /// blocks shed so far
    pub shed_blocks: usize,
    /// the lock is that remembered station, not yet seen to be gone
    on_partner: bool,
    /// the kept station has been found since back on receive
    partner_seen: bool,
    /// characters read since the last lock
    chars: usize,
    /// the word being read on this lock and the last whole one (`partner_turnover`)
    word: Vec<u8>,
    last_word: Vec<u8>,
    /// power seen per station since back on receive: (Hz, summed power)
    acc: Vec<(f64, f64)>,
    /// the operator asked for the next station (`next`): it may lie outside the window
    asked_next: bool,
    /// the last detection's peaks (Hz, dB over the floor's 6 dB threshold not applied), for traces
    pub last_peaks: Vec<(f64, f64)>,
    pub detections: usize,
    /// transmit -> receive changes so far
    pub tx_ends: usize,
    /// moves of the channel to the other side of a QSO (`manual_follow_s`)
    pub follows: usize,
    /// stations taken by the quick look (`manual_follow_s`), not the detector
    pub captures: usize,
    /// when the channel's station last keyed (s, `manual_follow_s`)
    last_on: f64,
    /// when our own transmission last ended (s)
    tx_off_at: f64,
    /// the channel's station's level in 0.1 s (`manual_follow_s`)
    held_level: f32,
    /// each move: (time s, from Hz, to Hz, audio read again s); off unless set to `Some`
    pub follow_log: Option<Vec<(f64, f64, f64, f64)>>,
    /// dial moves so far
    pub dials: usize,
    /// when the dial will have been still long enough to start at the pitch (`dial`), s
    settle_at: Option<f64>,
    /// locked at the pitch after a dial move, not yet onto the station there
    settled: bool,
    /// how far the dial has moved since the lock, Hz
    dial_off: f64,
    /// the next lock is the first since our transmission ended: the decoder keeps its noise
    /// estimate (from before the transmission)
    after_tx: bool,
    /// the audio since we went back on receive (at most `ROUND_MAX`), the stations seen in the
    /// window meanwhile (Hz, strongest power) and the frequencies locked onto: `side_decode`
    round: Vec<f32>,
    /// (Hz, strongest power, detections, first and last seen, s)
    round_peaks: Vec<(f64, f64, usize, f64, f64)>,
    round_locks: Vec<f64>,
    /// detections a station needs for `side_decode`
    pub side_min: usize,
    /// skip, besides the station decoded, every one locked onto this stretch of receive (the
    /// early start at the pitch included)
    pub side_skip_locks: bool,
    /// with `manual`: where the operator put the channel (Hz), and whether the station there
    /// has been found (then only the AFC follows it, until it is gone for `release` s)
    anchor: Option<f64>,
    captured: bool,
    /// characters as they come, (ASCII, confidence), across locks: b'\n' starts each new
    /// station (the caller drains it; the decoder's own `chars` are moved here)
    pub out: Vec<(u8, f32)>,
}

impl<'a> Single<'a> {
    pub fn new(dec: Decoder<'a>, cfg: Config) -> Self {
        let win = (0..SEG).map(|k| (0.5 - 0.5 * cos(2.0 * PI * k as f64 / (SEG - 1) as f64)) as f32).collect();
        let cs = (0..SEG).map(|k| cos(2.0 * PI * k as f64 / SEG as f64) as f32).collect();
        let sn = (0..SEG).map(|k| sin(2.0 * PI * k as f64 / SEG as f64) as f32).collect();
        let steer = Steer::new(0.0, cfg.bw / 2.0);
        Self {
            cfg,
            dec,
            f: None,
            pinned: false,
            steer,
            seen: 0.0,
            hist: vec![0.0; HIST],
            mute: crate::mute::Mute::new(),
            n: 0,
            next_det: 0.5,
            prev_peaks: Vec::new(),
            win,
            cs,
            sn,
            y: Vec::new(),
            segs: VecDeque::new(),
            avoid: Vec::new(),
            cands: Vec::new(),
            wait: 0.0,
            last_char: None,
            last_out: b'\n',
            spacings: VecDeque::new(),
            locks: 0,
            tx: false,
            rx_from: 0,
            early: false,
            rx_at: None,
            partner: None,
            tx_at: 0.0,
            hurry: false,
            shed: false,
            replay: 0,
            shed_blocks: 0,
            on_partner: false,
            partner_seen: false,
            chars: 0,
            word: Vec::new(),
            last_word: Vec::new(),
            acc: Vec::new(),
            asked_next: false,
            last_peaks: Vec::new(),
            detections: 0,
            dials: 0,
            settle_at: None,
            settled: false,
            dial_off: 0.0,
            tx_ends: 0,
            follows: 0,
            captures: 0,
            last_on: 0.0,
            tx_off_at: 0.0,
            held_level: 0.0,
            follow_log: None,
            after_tx: false,
            round: Vec::new(),
            round_peaks: Vec::new(),
            round_locks: Vec::new(),
            side_min: 2,
            side_skip_locks: false,
            anchor: None,
            captured: false,
            out: Vec::new(),
        }
    }

    /// Stream time, s.
    pub fn t(&self) -> f64 {
        self.n as f64 / FS as f64
    }

    /// The last `n` samples (up to 3 s, and none from before we last went back to receive).
    fn recent(&self, n: usize) -> Vec<f32> {
        let n = n.min(self.n - self.rx_from).min(HIST);
        let i = self.n % HIST;
        let mut v = Vec::with_capacity(n);
        if n > i {
            v.extend_from_slice(&self.hist[HIST - (n - i)..]);
            v.extend_from_slice(&self.hist[..i]);
        } else {
            v.extend_from_slice(&self.hist[i - n..i]);
        }
        v
    }

    /// Feed audio at 3200 Hz, any block size.
    pub fn push(&mut self, x: &[f32]) {
        for b in x.chunks(320) {
            // a receiver muted by our transmission is given the band's noise first (mute.rs)
            match self.mute.process(b) {
                Some(y) => self.step(&y),
                None => self.step(b),
            }
        }
    }

    fn step(&mut self, x: &[f32]) {
        for &v in x {
            self.hist[self.n % HIST] = v;
            self.n += 1;
        }
        if !self.tx {
            self.round.extend_from_slice(x);
            if self.round.len() > ROUND_MAX {
                self.round.drain(..self.round.len() - ROUND_MAX);
            }
        }
        if self.n % SEG == 0 && self.n - self.rx_from >= SEG {
            self.segment();
            if self.cfg.manual && self.cfg.manual_follow_s > 0.0 {
                self.follow(x.len());
            }
        }
        let t = self.t();
        if let (true, None, Some(p)) = (self.cfg.manual, self.f, self.cfg.pitch) {
            self.tune(p, false);
        }
        if let (true, None, false, Some(p)) = (self.cfg.fixed, self.f, self.tx, self.cfg.pitch) {
            self.lock(p, false, 0);
        }
        if let (Some(ts), Some(p)) = (self.settle_at, self.cfg.pitch) {
            if t >= ts {
                self.settle_at = None;
                self.after_tx = true;
                self.lock(p, false, 0);
                self.settled = true;
                self.next_det = t + 0.5;
            }
        }
        if t >= self.next_det {
            self.next_det = t + 0.5;
            self.track(x.len());
        }
        let resting = self.tx && t - self.tx_at > self.cfg.tx_tail_s;
        if self.shed && self.f.is_some() {
            self.shed_blocks += 1;
        }
        if self.f.is_some() && !resting && !self.shed {
            self.feed(x);
            if !self.cfg.manual && !self.pinned && t - self.seen > self.cfg.release {
                self.f = None;
            }
        }
    }

    fn feed(&mut self, x: &[f32]) {
        let mut y = core::mem::take(&mut self.y);
        y.clear();
        let t0 = crate::prof::now();
        self.steer.process(x, &mut y);
        crate::prof::add(crate::prof::Part::Steer, t0);
        self.dec.push(&y);
        self.y = y;
        self.drain();
    }

    /// The decoder's new characters to `out`.
    fn drain(&mut self) {
        let chars: Vec<_> = self.dec.chars.drain(..).collect();
        for c in chars {
            self.add_char(c.ch, c.prob, c.time_s());
        }
    }

    /// The band's bins: (first computed bin, count), one either side of lo..=hi.
    fn bins(&self) -> (usize, usize, usize, usize) {
        let df = FS as f64 / SEG as f64;
        let k0 = (libm::ceil(self.cfg.lo / df) as usize).max(1);
        let k1 = ((self.cfg.hi / df) as usize).min(SEG / 2 - 1);
        (k0, k1, k0 - 1, k1 + 2 - (k0 - 1))
    }

    /// The power spectrum of the newest 320 samples (Hann window), kept for the next 1.5 s.
    fn segment(&mut self) {
        let t0 = crate::prof::now();
        let (_, _, kb, nk) = self.bins();
        let x = self.recent(SEG);
        let mut seg = [0.0f32; SEG];
        for (k, s) in seg.iter_mut().enumerate() {
            *s = x[k] * self.win[k];
        }
        if self.segs.len() == 3 * FS / 2 / SEG {
            self.segs.pop_front();
        }
        // the bins split between the two cores, into a buffer made here (see ops::par2)
        let mut p = vec![0.0f32; nk];
        {
            let pp = ops::Shared(p.as_mut_ptr());
            let (seg, cs, sn) = (&seg, &self.cs, &self.sn);
            let half = nk / 2;
            ops::par2(&move |q| {
                let (j0, j1) = if q == 0 { (0, half) } else { (half, nk) };
                for j in j0..j1 {
                    let k = kb + j;
                    let (mut a, mut b) = (0.0f32, 0.0f32);
                    let mut idx = 0usize;
                    for &s in seg.iter() {
                        a += s * cs[idx];
                        b += s * sn[idx];
                        idx += k;
                        if idx >= SEG {
                            idx -= SEG;
                        }
                    }
                    // SAFETY: j < nk = p.len(); the jobs take disjoint j
                    unsafe { *pp.get().add(j) = a * a + b * b };
                }
            });
        }
        self.segs.push_back(p);
        crate::prof::add(crate::prof::Part::Lock, t0);
    }

    /// `manual_follow_s`, each 0.1 s: the channel's station has not keyed for that long and
    /// another within `manual_hz` of where the operator put the channel keys now: the channel
    /// goes to it (the other side of the QSO) and reads again the audio since the last station
    /// last keyed. Judged on the newest 0.1 s spectra, not the detector's 1.5 s average (on the
    /// IC-705 pileup of 2026-12-19 that left the move 0.85-2.6 s after the caller began, and
    /// its first characters unread).
    fn follow(&mut self, cur: usize) {
        let (Some(f), Some(a), false) = (self.f, self.anchor, self.tx) else { return };
        // in our own QSO the other side is ours, and whoever else sends is a tail-ender (CQ
        // corpus: following them cost calls and wrote their text): listening only
        let in_qso = self.tx_ends > 0 && self.t() - self.tx_off_at < FOLLOW_AFTER_TX_S;
        // just back on receive: a station nearer to where the operator put the channel than
        // the one taken (the first to key) takes over, as the detector's choice would have
        let settling = self.captured && self.tx_ends > 0 && self.t() - self.tx_off_at < RECAPTURE_S;
        if self.captured && in_qso && !settling {
            return;
        }
        let m = self.segs.len();
        if m < FOLLOW_SEGS {
            return;
        }
        let t = self.t();
        let df = FS as f64 / SEG as f64;
        let (k0, k1, kb, nk) = self.bins();
        // the band's floor: the median over the detector's 1.5 s, which keying hardly moves
        let mut avg = vec![0.0f32; nk];
        for sg in &self.segs {
            for (v, &p) in avg.iter_mut().zip(sg) {
                *v += p / m as f32;
            }
        }
        let mut band: Vec<f32> = avg[k0 - kb..=k1 - kb].to_vec();
        band.sort_by(f32::total_cmp);
        let floor = band[band.len() / 2] + 1e-20;
        // a single 0.1 s of noise passes 6 dB over the floor often (and the weak stations of a
        // pileup more so): a station keys when within FOLLOW_HELD_DB of its own level, and a new
        // one counts from FOLLOW_ON_DB over the floor
        let on = libm::powf(10.0, FOLLOW_ON_DB / 10.0) * floor;
        let newest = &self.segs[m - 1];
        let near = |k: f64| (libm::round(k / df) as usize).clamp(k0, k1) - kb;
        // the channel's station keying in the newest 0.1 s (its bin or a neighbour)
        let kf = near(f);
        if !self.captured || settling {
            // no station yet (back on receive after our transmission): the one keying now
            // nearest to where the operator put the channel, from the first 0.1 s it shows in
            // (the detector's 1.5 s average took it 1-2 s late, without the start of its call)
            let reach = self.cfg.manual_hz;
            let mut best: Option<(f64, f32)> = None;
            for k in k0..=k1 {
                let g = k as f64 * df;
                if (g - a).abs() > reach || (settling && (g - a).abs() >= (f - a).abs() - 20.0) {
                    continue;
                }
                let j = k - kb;
                let p = newest[j];
                if p <= on || p < newest[j - 1] || p <= newest[j + 1] {
                    continue;
                }
                if !self.segs.iter().rev().skip(1).take(FOLLOW_SEGS - 1).any(|sg| sg[j - 1..=j + 1].iter().any(|&q| q > on)) {
                    continue;
                }
                let (l, c, r) = (libm::logf(newest[j - 1] + 1e-20), libm::logf(p), libm::logf(newest[j + 1] + 1e-20));
                let den = l - 2.0 * c + r;
                let gk = g + if den != 0.0 { 0.5 * (l - r) / den } else { 0.0 } as f64 * df;
                if best.is_none_or(|b| (gk - a).abs() < (b.0 - a).abs()) {
                    best = Some((gk, p));
                }
            }
            // taken at once (waiting 0.4 or 0.8 s for the others who answer, to take the
            // nearest, cost calls on the CQ corpus: 118 -> 87, 81 of 212)
            let Some((g, pg)) = best else { return };
            // read again since we were back on receive (at most MANUAL_BACK_S)
            let since = if self.tx_ends > 0 { t - self.tx_off_at } else { MANUAL_BACK_S };
            self.captured = true;
            self.seen = t;
            self.last_on = t;
            self.held_level = pg;
            self.captures += 1;
            self.move_to(g, ((since.min(MANUAL_BACK_S)) * FS as f64) as usize, cur);
            return;
        }
        let p = newest[kf - 1..=kf + 1].iter().fold(0.0f32, |a, &b| a.max(b));
        // its level: the loudest 0.1 s since it was taken, falling 1 dB a second
        self.held_level = (self.held_level * libm::powf(10.0, -0.01)).max(p);
        if p > on && p > self.held_level * libm::powf(10.0, -FOLLOW_HELD_DB / 10.0) {
            self.last_on = t;
            return;
        }
        if t - self.last_on < self.cfg.manual_follow_s {
            return;
        }
        // another keying now: a peak in the newest 0.1 s, also on in one of the 0.3 s before
        let reach = self.cfg.manual_hz;
        let mut best: Option<(f64, f32)> = None;
        for k in k0..=k1 {
            let g = k as f64 * df;
            if (g - a).abs() > reach || (g - f).abs() <= 20.0 {
                continue;
            }
            let j = k - kb;
            let p = newest[j];
            if p <= on || p < newest[j - 1] || p <= newest[j + 1] {
                continue;
            }
            if !self.segs.iter().rev().skip(1).take(FOLLOW_SEGS - 1).any(|sg| sg[j - 1..=j + 1].iter().any(|&q| q > on)) {
                continue;
            }
            if best.is_none_or(|b| p > b.1) {
                let (l, c, r) = (libm::logf(newest[j - 1] + 1e-20), libm::logf(p), libm::logf(newest[j + 1] + 1e-20));
                let den = l - 2.0 * c + r;
                let off = if den != 0.0 { 0.5 * (l - r) / den } else { 0.0 };
                best = Some((g + off as f64 * df, p));
            }
        }
        let Some((g, pg)) = best else { return };
        self.held_level = pg;
        let back = ((t - self.last_on + 0.2).min(MANUAL_BACK_S) * FS as f64) as usize;
        self.seen = t;
        self.last_on = t;
        self.follows += 1;
        if let Some(l) = self.follow_log.as_mut() {
            l.push((t, f, g, back as f64 / FS as f64));
        }
        self.move_to(g, back, cur);
    }

    /// The channel onto `g`, reading again the last `back` samples through it (no fresh start:
    /// the decoder goes on, so the text reads on as one QSO).
    fn move_to(&mut self, g: f64, back: usize, cur: usize) {
        self.f = Some(g);
        self.steer = Steer::new(g, self.cfg.bw / 2.0);
        let mut h = self.recent(back.min(HIST));
        h.truncate(h.len().saturating_sub(cur));
        let mut y = Vec::with_capacity(h.len());
        for b in h.chunks(320) {
            self.steer.process(b, &mut y);
        }
        for b in y.chunks(320) {
            self.dec.push(b);
        }
        self.drain();
    }

    /// Signals in the band now: (frequency, power).
    fn detect(&mut self) -> Vec<(f64, f64)> {
        let t0 = crate::prof::now();
        let m = self.segs.len();
        if m < 2 {
            return Vec::new();
        }
        let df = FS as f64 / SEG as f64;
        let (k0, k1, kb, nk) = self.bins();
        let mut p = vec![0.0f64; nk];
        for sg in &self.segs {
            for (a, &b) in p.iter_mut().zip(sg) {
                *a += b as f64;
            }
        }
        p.iter_mut().for_each(|v| *v /= m as f64);
        let mut band: Vec<f64> = (k0..=k1).map(|k| p[k - kb]).collect();
        band.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let nb = band.len();
        let floor = if nb % 2 == 1 { band[nb / 2] } else { 0.5 * (band[nb / 2 - 1] + band[nb / 2]) } + 1e-20;
        let mut peaks: Vec<(f64, f64)> = Vec::new();
        for k in k0..=k1 {
            let (pm, pk, pp) = (p[k - 1 - kb], p[k - kb], p[k + 1 - kb]);
            if pk >= pm && pk > pp && 10.0 * libm::log10(pk / floor) >= self.cfg.thresh_db {
                let (a, b, c) = (libm::log(pm + 1e-20), libm::log(pk + 1e-20), libm::log(pp + 1e-20));
                let den = a - 2.0 * b + c;
                let off = if den != 0.0 { 0.5 * (a - c) / den } else { 0.0 };
                peaks.push((k as f64 * df + off * df, pk));
            }
        }
        let strong = libm::pow(10.0, 1.5);
        let peaks: Vec<(f64, f64)> = peaks
            .iter()
            .copied()
            .filter(|&(fk, pk)| !peaks.iter().any(|&(fj, pj)| (fj - fk).abs() <= 60.0 && pj > pk * strong))
            .collect();
        let prev = core::mem::replace(&mut self.prev_peaks, peaks.iter().map(|p| p.0).collect());
        let cur = self.f;
        let out = peaks
            .into_iter()
            .filter(|&(fk, _)| cur.is_some_and(|f| (fk - f).abs() <= 20.0) || prev.iter().any(|g| (fk - g).abs() <= 15.0))
            .collect();
        crate::prof::add(crate::prof::Part::Lock, t0);
        out
    }

    /// The pause after which a space goes in, s: 3.5 times the median spacing of characters
    /// lately (the sender's speed), within 2..4 s. Word gaps themselves are the model's job;
    /// this only keeps text from running on after a pause.
    pub fn gap_s(&self) -> f64 {
        if self.spacings.len() < 4 {
            return 2.0;
        }
        let mut v: Vec<f64> = self.spacings.iter().copied().collect();
        v.sort_by(|a, b| a.total_cmp(b));
        (3.5 * v[v.len() / 2]).clamp(2.0, 4.0)
    }

    /// A character to `out`, with a space before it when the sender paused for longer than a
    /// word gap and the model gave none (the model sometimes runs words together).
    fn add_char(&mut self, ch: u8, prob: f32, t: f64) {
        if ch == b' ' {
            self.end_word();
            self.last_char = None;
            if self.last_out != b' ' && self.last_out != b'\n' {
                self.out.push((b' ', prob));
                self.last_out = b' ';
            }
            return;
        }
        if let Some(prev) = self.last_char {
            let dt = t - prev;
            if dt > self.gap_s() {
                self.end_word();
                if self.last_out != b' ' && self.last_out != b'\n' {
                    self.out.push((b' ', 1.0));
                }
            } else {
                self.spacings.push_back(dt);
                if self.spacings.len() > 16 {
                    self.spacings.pop_front();
                }
            }
        }
        self.last_char = Some(t);
        if self.word.len() < 16 {
            self.word.push(ch);
        }
        self.chars += 1;
        self.last_out = ch;
        self.out.push((ch, prob));
    }

    /// Follow the station we have, or lock onto the strongest. `cur` samples of the newest
    /// block are not fed yet (step feeds them).
    fn track(&mut self, cur: usize) {
        let t = self.t();
        let peaks = self.detect();
        self.last_peaks = peaks.clone();
        self.detections += 1;
        let now = self.t();
        for p in &peaks {
            if self.cfg.pitch.is_some_and(|pt| (p.0 - pt).abs() > self.cfg.pitch_hz) {
                continue;
            }
            match self.round_peaks.iter_mut().find(|q| (q.0 - p.0).abs() <= 12.0) {
                Some(q) => {
                    q.2 += 1;
                    q.4 = now;
                    if p.1 > q.1 {
                        (q.0, q.1) = *p;
                    }
                }
                None => self.round_peaks.push((p.0, p.1, 1, now, now)),
            }
        }
        // candidates: a peak within 20 Hz of one updates it (AFC-like); kept 4 s after last heard
        for &(fk, _) in &peaks {
            match self.cands.iter_mut().find(|c| (c.0 - fk).abs() <= 20.0) {
                Some(c) => *c = (fk, t),
                None => self.cands.push((fk, t)),
            }
        }
        let keep = self.cfg.keep;
        self.cands.retain(|c| t - c.1 <= keep);
        if self.cfg.manual {
            // the station near where the operator put the channel: found once (the channel
            // moves onto it, nothing replayed), then followed by the AFC within reach of that
            // place; found again only once it has been gone for `release` s of receive
            if let (Some(f), Some(a)) = (self.f, self.anchor) {
                let reach = self.cfg.manual_hz;
                if self.captured && t - self.seen > self.cfg.release {
                    self.captured = false;
                }
                if self.captured {
                    let near = peaks.iter().map(|p| p.0).min_by(|x, y| (x - f).abs().total_cmp(&(y - f).abs()));
                    if let Some(g) = near.filter(|g| (g - f).abs() <= 20.0) {
                        self.seen = t;
                        let nf = (f + self.cfg.afc * (g - f)).clamp(a - reach, a + reach);
                        self.f = Some(nf);
                        self.steer.f = nf;
                    }
                } else if let Some(g) = peaks
                    .iter()
                    .map(|p| p.0)
                    .filter(|g| (g - a).abs() <= reach)
                    .min_by(|x, y| (x - a).abs().total_cmp(&(y - a).abs()))
                {
                    self.captured = true;
                    self.seen = t;
                    self.last_on = t;
                    self.held_level = 0.0;
                    self.f = Some(g);
                    self.steer.f = g;
                }
            }
            return;
        }
        if self.cfg.fixed {
            if self.f.is_some() {
                self.seen = t;
            }
            return;
        }
        if self.cfg.accumulate {
            for &(fk, pk) in &peaks {
                match self.acc.iter_mut().find(|c| (c.0 - fk).abs() <= 10.0) {
                    Some(c) => c.1 += pk,
                    None => self.acc.push((fk, pk)),
                }
            }
        }
        // a station at the pitch takes over from one off it (the operator tuned it in)
        // ... unless another station is `strong_db` stronger: then that one (in a pileup the
        // operator answers the loud caller, wherever it is)
        let tuned = |s: &Self, peaks: &[(f64, f64)]| -> Option<f64> {
            let pt = s.cfg.pitch?;
            let free: Vec<&(f64, f64)> = peaks.iter().filter(|p| !s.avoid.iter().any(|a| (a.0 - p.0).abs() <= 30.0)).collect();
            let near = free
                .iter()
                .filter(|p| (p.0 - pt).abs() <= s.cfg.pitch_hz)
                .min_by(|a, b| (a.0 - pt).abs().total_cmp(&(b.0 - pt).abs()))?;
            let cq = s.rx_at.is_some_and(|r| s.t() - r <= s.cfg.reselect_s);
            if s.cfg.strong_cq && !cq {
                return Some(near.0);
            }
            let loud = free
                .iter()
                .filter(|p| !s.cfg.strong_cq || (p.0 - pt).abs() <= s.cfg.pitch_hz)
                .max_by(|a, b| a.1.total_cmp(&b.1))?;
            Some(if loud.1 > near.1 * libm::pow(10.0, s.cfg.strong_db / 10.0) { loud.0 } else { near.0 })
        };
        let pick = |s: &Self, peaks: &[(f64, f64)]| -> Option<f64> {
            if !s.cfg.strongest {
                return tuned(s, peaks);
            }
            let pt = s.cfg.pitch?;
            let power = |p: &(f64, f64)| -> f64 {
                if s.cfg.accumulate {
                    s.acc.iter().find(|c| (c.0 - p.0).abs() <= 10.0).map_or(p.1, |c| c.1)
                } else {
                    p.1
                }
            };
            peaks
                .iter()
                .filter(|p| (p.0 - pt).abs() <= s.cfg.pitch_hz && !s.avoid.iter().any(|a| (a.0 - p.0).abs() <= 30.0))
                .max_by(|a, b| power(a).total_cmp(&power(b)))
                .map(|p| p.0)
        };
        if let (Some(f), false, Some(pt)) = (self.f, self.pinned, self.cfg.pitch) {
            if (f - pt).abs() > self.cfg.pitch_hz && t >= self.wait {
                if let Some(g) = pick(self, &peaks).filter(|g| (g - f).abs() > 20.0) {
                    self.lock(g, false, cur);
                    return;
                }
            }
        }
        if let (Some(f), false, Some(r)) = (self.f, self.pinned, self.rx_at) {
            if self.on_partner && self.cfg.partner_hold_s > 0.0 {
                if peaks.iter().any(|p| (p.0 - f).abs() <= 20.0) {
                    self.partner_seen = true;
                } else if !self.partner_seen && t - r >= self.cfg.partner_hold_s {
                    if let Some(g) = pick(self, &peaks).or_else(|| self.anywhere(&peaks)).filter(|g| (g - f).abs() > 20.0) {
                        self.lock(g, false, cur);
                        return;
                    }
                }
            } else if t - r <= self.cfg.reselect_s && self.on_partner {
                // the station of our QSO: it stays while it is there; gone (we called CQ and
                // someone answered elsewhere, perhaps off our frequency), choose as from no lock
                if peaks.iter().any(|p| (p.0 - f).abs() <= 20.0) {
                    // there: kept (the AFC below follows it)
                } else if let Some(g) = pick(self, &peaks)
                    .or_else(|| self.anywhere(&peaks))
                    .filter(|g| (g - f).abs() > 20.0)
                {
                    self.lock(g, false, cur);
                    return;
                }
            } else if t - r <= self.cfg.reselect_s {
                let here = peaks.iter().filter(|p| (p.0 - f).abs() <= 20.0).map(|p| p.1).fold(0.0, f64::max);
                let need = here * libm::pow(10.0, self.cfg.switch_db / 10.0);
                let power = |g: f64| peaks.iter().find(|p| p.0 == g).map_or(0.0, |p| p.1);
                if let Some(g) = pick(self, &peaks).filter(|g| (g - f).abs() > 20.0 && power(*g) > need) {
                    self.lock(g, false, cur);
                    return;
                }
            }
        }
        // decoding at the pitch since the return to receive: the first station found moves the
        // channel onto it if it is within 20 Hz (the decoder has been hearing it), else a lock
        // chosen as from no lock (the same rule, the same wait)
        if self.early && self.f.is_some() && t >= self.wait {
            if let Some(g) = pick(self, &peaks) {
                let f = self.f.unwrap();
                self.early = false;
                if (g - f).abs() <= self.cfg.early_keep_hz {
                    self.seen = t;
                    self.f = Some(g);
                    self.steer.f = g;
                } else {
                    self.lock(g, false, cur);
                }
                return;
            }
        }
        // started at the pitch after a dial move (step): the first detection puts the channel
        // on the station actually there (the dial lands within some 30 Hz), decoder running on
        if self.f.is_some() && self.settled {
            if let Some(g) = tuned(self, &peaks) {
                self.settled = false;
                self.seen = t;
                self.f = Some(g);
                self.steer.f = g;
                return;
            }
        }
        if let Some(f) = self.f {
            let near = peaks.iter().map(|p| p.0).min_by(|a, b| (a - f).abs().total_cmp(&(b - f).abs()));
            if let Some(g) = near.filter(|g| (g - f).abs() <= 20.0) {
                self.seen = t;
                let nf = f + self.cfg.afc * (g - f);
                self.f = Some(nf);
                self.steer.f = nf;
            }
            return;
        }
        if t < self.wait {
            return;
        }
        self.avoid.retain(|a| a.1 > t);
        let peaks: Vec<(f64, f64)> = peaks.into_iter().filter(|p| !self.avoid.iter().any(|a| (a.0 - p.0).abs() <= 30.0)).collect();
        if let Some(f) = pick(self, &peaks).or_else(|| self.anywhere(&peaks)) {
            self.lock(f, false, cur);
        }
    }

    /// No station at the pitch: the strongest anywhere, unless `window_only`.
    fn anywhere(&self, peaks: &[(f64, f64)]) -> Option<f64> {
        if self.cfg.window_only && self.cfg.pitch.is_some() && !self.asked_next {
            return None;
        }
        peaks.iter().max_by(|a, b| a.1.total_cmp(&b.1)).map(|p| p.0)
    }

    /// How far (s) the device is behind the audio it was given. Over `hurry_s` the catch-ups
    /// shrink; over `shed_s` the decoder is not fed until the device is back under `hurry_s`.
    /// Latency matters more on the air than every character.
    pub fn set_behind(&mut self, behind: f64) {
        if self.cfg.manual {
            // nothing hurries: there are no catch-ups. Only an overload sheds (the decoder is
            // not fed until the device is back under `hurry_s`), then it goes on where it is
            if behind > self.cfg.shed_s {
                self.shed = true;
            } else if behind <= self.cfg.hurry_s {
                self.shed = false;
            }
            return;
        }
        let hurry = behind > self.cfg.hurry_s;
        if hurry != self.hurry {
            self.hurry = hurry;
            if hurry {
                self.replay = self.dec.replay_chunks;
                self.dec.replay_chunks = 0;
            } else {
                self.dec.replay_chunks = self.replay;
            }
        }
        if behind > self.cfg.shed_s {
            self.shed = true;
        } else if !hurry && self.shed {
            // caught up: the decoder starts afresh on the station (a hurried catch-up)
            self.shed = false;
            self.hurry = true;
            if let Some(f) = self.f {
                let pinned = self.pinned;
                self.lock(f, pinned, 0);
            }
            self.hurry = false;
        }
    }

    /// The receiver's CW pitch changed (the operator's taste: the IC-705 sets 300-900 Hz). The
    /// band searched moves with it, 300 Hz below to 500 Hz above (400-1200 Hz at 700 Hz): the
    /// rig's CW filter moves with the pitch too, and the detector's floor (the band's median)
    /// needs the same share of the band inside the filter. A band only widened (150-1200 Hz
    /// at 400) is mostly outside the filter; the floor then sits under the noise in it, noise
    /// peaks pass, and the AFC wanders off a station between its overs (pitch-400 sweep: 33 %
    /// CER against 6 %). The detector's history is dropped when the band changes.
    pub fn set_pitch(&mut self, p: f64) {
        self.cfg.pitch = Some(p);
        let (lo, hi) = ((p - 300.0).max(50.0), (p + 500.0).min(1550.0));
        if (lo, hi) != (self.cfg.lo, self.cfg.hi) {
            self.cfg.lo = lo;
            self.cfg.hi = hi;
            self.segs.clear();
            self.prev_peaks.clear();
            self.cands.clear();
            self.acc.clear();
        }
        if self.cfg.manual {
            // the operator's place is the pitch, unless they tapped a station
            if !self.pinned && self.anchor.is_some_and(|a| a != p) {
                self.tune(p, false);
            }
            return;
        }
        if self.f.is_some_and(|f| (f - p).abs() > self.cfg.pitch_hz) && !self.pinned {
            self.f = None;
        }
    }

    fn end_word(&mut self) {
        if !self.word.is_empty() {
            self.last_word = core::mem::take(&mut self.word);
        }
    }

    /// Whether the last word read on this lock hands the turn back (`partner_turnover`).
    fn turnover(&self) -> bool {
        let w = if self.word.is_empty() { &self.last_word } else { &self.word };
        let w = core::str::from_utf8(w).unwrap_or("");
        matches!(w, "K" | "BK" | "KN") || is_call(w)
    }

    /// `manual`: put the channel at f (Hz) from now on, the operator's choice (pinned: a tapped
    /// station, whose place moves with the dial). Nothing is caught up on and the decoder goes
    /// on: the channel just moves (phase-continuously).
    fn tune(&mut self, f: f64, pinned: bool) {
        if self.f.is_none() {
            self.steer = Steer::new(f, self.cfg.bw / 2.0);
        } else {
            self.steer.f = f;
        }
        if self.locks > 0 {
            self.out.push((b'\n', 1.0));
            self.last_out = b'\n';
        }
        self.locks += 1;
        self.last_char = None;
        self.f = Some(f);
        self.anchor = Some(f);
        // a tapped station is the one meant; at the pitch, the station there is still to find
        self.captured = pinned;
        self.pinned = pinned;
        self.seen = self.t();
        self.round_locks.push(f);
    }

    /// Lock onto f (Hz), from now on (pinned: it stays until replaced); catches up on the
    /// last 3 s except the `cur` newest samples.
    fn lock(&mut self, f: f64, pinned: bool, cur: usize) {
        // a lock out of the early start at the pitch is still the first after our TX
        let was_early = core::mem::take(&mut self.early);
        self.asked_next = false;
        self.on_partner = false;
        self.partner_seen = false;
        self.chars = 0;
        self.word.clear();
        self.last_word.clear();
        self.settled = false;
        self.dial_off = 0.0;
        self.f = Some(f);
        self.pinned = pinned;
        self.seen = self.t();
        self.round_locks.push(f);
        if self.locks > 0 {
            self.out.push((b'\n', 1.0));
            self.last_out = b'\n';
        }
        self.locks += 1;
        self.last_char = None;
        self.steer = Steer::new(f, self.cfg.bw / 2.0);
        // after our own transmission: a chunk of silence (the muted receiver) leads in, in
        // place of the noise lead below
        // (without `lead` the noise estimate is still kept after our TX: only the lead goes)
        // the lead goes in once, at the return to receive: not again when the early start at
        // the pitch hands over to a station farther off (its catch-up is lag enough)
        let from_tx = core::mem::take(&mut self.after_tx);
        let after_tx = (from_tx || was_early) && self.dec.noise_ready();
        let quiet_lead = after_tx && (from_tx || self.cfg.lead_relock) && self.cfg.lead;
        if after_tx {
            self.dec.fresh();
            if quiet_lead {
                self.dec.quiet_lead(1);
            }
        } else {
            self.dec.restart();
        }
        // hurried: 1.5 s, the least that still gives the noise lead below its 1 s to measure
        let full = ((self.cfg.catchup_s * FS as f64) as usize).min(HIST);
        let mut h = self.recent(if self.hurry { full.min(3 * FS / 2) } else { full });
        h.truncate(h.len().saturating_sub(cur));
        // The model was only ever taught clips that open with noise; started in the middle of
        // a transmission it can stay silent for good (its resets replay from the middle
        // again). So 0.5 s of white noise at the channel's own noise level goes in first.
        // On the 40m clip, a lock onto the 880 Hz station at 3.5-6.5 s read nothing at 8
        // start times of 8 without a lead and all 8 with one. (A lead of silence works too
        // but drags the noise estimate down and costs elsewhere; the quietest 0.5 s of the
        // catch-up still holds keying when the station sends without a pause.)
        let t0 = crate::prof::now();
        let mut y = Vec::with_capacity(h.len());
        for b in h.chunks(320) {
            self.steer.process(b, &mut y);
        }
        crate::prof::add(crate::prof::Part::Steer, t0);
        if !after_tx && self.cfg.lead {
            for b in noise_lead(&y, self.steer.f, self.cfg.bw).chunks(320) {
                self.dec.push(b);
            }
        }
        for b in y.chunks(320) {
            self.dec.push(b);
        }
        self.drain();
    }

    /// Our own transmitter on or off, as the radio reports it (CI-V 1C 00). While it is on, the
    /// audio (the radio's muted receiver) goes on as before, so the decoder finishes the last
    /// characters it heard. Back on receive, whoever answers is a new station: the lock is let
    /// go, the stations heard before are forgotten, and the next lock (onto the one nearest the
    /// pitch) starts the decoder afresh: a chunk of silence, then the audio since the change
    /// (nothing from before it). The noise estimate from before the transmission is kept: the
    /// muted seconds stay out of it (in a 50 Hz channel the answer alone would be its 90% point).
    /// A held station is let go too. The 4 s idle reset (and the onset reset, if on) go on as
    /// before.
    pub fn set_tx(&mut self, on: bool) {
        if on == self.tx {
            return;
        }
        self.tx = on;
        self.dec.hold_noise = on;
        if on {
            self.partner = self.f.filter(|_| self.cfg.partner_hold_s <= 0.0 || self.chars > 0);
            self.tx_at = self.t();
        }
        if !on {
            self.tx_off_at = self.t();
        }
        if !on && self.cfg.manual {
            // the operator's station stays; the decoder goes on (the muted receiver's tail
            // leads it in) unless `manual_fresh`. Our own transmission does not count as the
            // station being gone.
            self.seen += self.t() - self.tx_at;
            self.tx_ends += 1;
            self.rx_at = Some(self.t());
            self.rx_from = self.n;
            self.prev_peaks.clear();
            self.segs.clear();
            self.next_det = self.t() + 0.5;
            self.round.clear();
            self.round_peaks.clear();
            self.round_locks.clear();
            if self.cfg.manual_rearm {
                self.captured = false;
            }
            if self.cfg.manual_fresh && self.dec.noise_ready() {
                self.dec.fresh();
                if self.cfg.lead {
                    self.dec.quiet_lead(1);
                }
                self.drain();
            }
            return;
        }
        if !on {
            if self.cfg.partner_turnover && !self.turnover() {
                self.partner = None;
            }
            self.after_tx = true;
            self.tx_ends += 1;
            self.f = None;
            self.pinned = false;
            self.cands.clear();
            self.avoid.clear();
            self.prev_peaks.clear();
            self.segs.clear();
            self.wait = self.t() + self.cfg.decide_after_s;
            self.rx_at = Some(self.t());
            self.acc.clear();
            self.rx_from = self.n;
            self.next_det = self.t() + 0.5;
            self.round.clear();
            self.round_peaks.clear();
            self.round_locks.clear();
            if let (true, Some(f)) = (self.cfg.keep_partner, self.partner.take()) {
                self.lock(f, false, 0);
                self.on_partner = true;
            } else if let (true, Some(p)) = (self.cfg.rx_at_pitch || self.cfg.fixed, self.cfg.pitch) {
                self.lock(p, false, 0);
                self.early = true;
            }
        }
    }

    /// The stations that called in the last stretch of receive besides the one decoded, read
    /// afterwards from the audio kept (`ROUND_MAX`): up to `max` of them, strongest first, as
    /// (Hz, power, text, the whole calls in it at `min_prob`: `SIDE_MIN_PROB` on the device). For the start of our own transmission, when the decoder rests and the
    /// CPU is free: the operator answered one of the callers by ear, and the screen can show the
    /// others' calls too (whom they answered is theirs to know, not ours to guess).
    pub fn side_decode(&self, max: usize, min_prob: f32) -> Vec<(f64, f64, Vec<u8>, Vec<String>, String)> {
        self.side_jobs(max)
            .iter()
            .map(|j| {
                let r = self.side_run(j);
                (j.f, j.power, r.text.clone(), r.calls(min_prob), r.words_debug())
            })
            .collect()
    }

    /// For checks: the stations seen this stretch of receive (Hz, power, detections) and the
    /// frequencies locked onto.
    pub fn round_seen(&self) -> (Vec<(f64, f64, usize)>, Vec<f64>) {
        (self.round_peaks.iter().map(|p| (p.0, p.1, p.2)).collect(), self.round_locks.clone())
    }

    /// `side_decode` in steps, for a device that reads one station at a time in the gaps:
    /// the stations to read, each with its own audio (copied: the round is let go on receive).
    pub fn side_jobs(&self, max: usize) -> Vec<SideJob> {
        // seen at `side_min` detections at least (0.5 s apart): a noise peak seldom is
        let mut c: Vec<_> = self
            .round_peaks
            .iter()
            .filter(|p| {
                p.2 >= self.side_min
                    && !(if self.side_skip_locks { &self.round_locks[..] } else { &[] })
                        .iter()
                        .chain(self.f.iter())
                        .any(|f| (f - p.0).abs() <= 20.0)
            })
            .copied()
            .collect();
        c.sort_by(|a, b| b.1.total_cmp(&a.1));
        // the audio kept starts at this time (s)
        let t_round = self.t() - self.round.len() as f64 / FS as f64;
        c.iter()
            .take(max)
            .map(|&(f, power, _, first, last)| {
                // only while it was heard: from 2 s before its first detection (a detection
                // looks back 1.5 s) to 1 s after its last
                // (from 3 s before: a weak station is found a while after it begins)
                let a0 = (first - 3.0 - t_round) * FS as f64;
                let a1 = (last + 1.0 - t_round) * FS as f64;
                let i0 = (a0.max(0.0) as usize).min(self.round.len());
                let i1 = (a1.max(0.0) as usize).clamp(i0, self.round.len());
                // the kept audio starts at the return to receive (nobody keys before it) unless
                // it was trimmed to ROUND_MAX
                let cut_start = a0 < 0.0 && self.round.len() >= ROUND_MAX;
                let cut_end = a1 > self.round.len() as f64;
                SideJob { f, power, audio: self.round[i0..i1].to_vec(), cut_start, cut_end }
            })
            .collect()
    }

    /// Read one `side_jobs` station with a decoder of its own, to the end.
    pub fn side_run(&self, job: &SideJob) -> SideReader<'a> {
        let mut r = self.side_reader(job);
        while r.step() {}
        r
    }

    /// `side_run` a step at a time (`SideReader::step`), for a device that must go back to the
    /// audio in between.
    pub fn side_reader(&self, job: &SideJob) -> SideReader<'a> {
        let mut steer = Steer::new(job.f, self.cfg.bw / 2.0);
        let mut y = Vec::with_capacity(job.audio.len());
        for b in job.audio.chunks(320) {
            steer.process(b, &mut y);
        }
        // the detector looks back 1.5 s, so a station that stopped just before our TX still
        // counts as heard to the end: look at the channel itself
        // (not at the start: the audio there begins with receive, where callers start at once,
        // and a check there dropped 16 good calls of 55 and no wrong one)
        let cut_end = job.cut_end && keying_at_end(&y);
        let mut feed = noise_lead(&y, job.f, self.cfg.bw);
        feed.extend_from_slice(&y);
        // the flush: silence to let the last chunks (and the look-ahead) out
        feed.extend(core::iter::repeat(0.0).take(FS * 3 / 2));
        SideReader {
            f: job.f,
            dec: Decoder::new(self.dec.model(), self.dec.reset_after_s),
            feed,
            at: 0,
            text: Vec::new(),
            chars: Vec::new(),
            cut_start: job.cut_start,
            cut_end,
        }
    }

    /// Our transmission is on and the decoder rests (`tx_tail_s` after it began): the CPU is free.
    pub fn resting(&self) -> bool {
        self.tx && self.t() - self.tx_at > self.cfg.tx_tail_s
    }

    /// The radio's dial moved (read over CI-V): every station in the audio moved by `shift` Hz
    /// (in CW the dial up moves them down; CW-R, the other way; the caller works it out). While
    /// the dial has moved less than the channel's width (`cfg.nudge`) in all since the lock, the
    /// lock follows the station and the decoder goes on. Past that, the operator has gone to
    /// another station: the lock (held or not) is let go, the stations heard before are
    /// forgotten and nothing from before is looked at again; once the dial has been still for
    /// `SETTLE_S` the decoder starts afresh at the pitch (keeping its noise estimate, as after
    /// our own transmission), and the first detection puts the channel on the station there.
    pub fn dial(&mut self, shift: f64) {
        if shift == 0.0 {
            return;
        }
        self.dials += 1;
        self.prev_peaks.clear();
        self.segs.clear();
        self.rx_from = self.n;
        self.next_det = self.t() + 0.5;
        self.dial_off += shift;
        if self.cfg.manual {
            // every station moved by `shift`: the channel goes with its station, within reach
            // of where the operator put it; a tapped station's place moves with it too
            if self.pinned {
                self.anchor = self.anchor.map(|a| a + shift);
            }
            if let (Some(f), Some(a)) = (self.f, self.anchor) {
                let nf = (f + shift).clamp(a - self.cfg.manual_hz, a + self.cfg.manual_hz);
                self.f = Some(nf);
                self.steer.f = nf;
            }
            for c in self.cands.iter_mut() {
                c.0 += shift;
            }
            return;
        }
        let near = |f: f64| self.cfg.pitch.map_or(true, |p| (f - p).abs() <= self.cfg.pitch_hz);
        match self.f {
            Some(f) if self.dial_off.abs() < self.cfg.nudge && near(f + shift) => {
                self.f = Some(f + shift);
                self.steer.f += shift;
                for c in self.cands.iter_mut() {
                    c.0 += shift;
                }
                for a in self.avoid.iter_mut() {
                    a.0 += shift;
                }
            }
            _ => {
                // the operator brings the station they want to the pitch: once the dial has
                // been still for `SETTLE_S`, the decoder starts afresh there (step), keeping its
                // noise estimate, without waiting for the detector
                self.f = None;
                self.pinned = false;
                self.cands.clear();
                self.avoid.clear();
                self.wait = 0.0;
                if self.cfg.pitch.is_some() {
                    self.settle_at = Some(self.t() + SETTLE_S);
                }
            }
        }
    }

    /// Pin a frequency; it stays until replaced.
    pub fn pin(&mut self, f: f64) {
        self.lock(f, true, 0);
    }

    /// The stations heard in the last few seconds, Hz.
    pub fn candidates(&self) -> Vec<f64> {
        self.cands.iter().map(|c| c.0).collect()
    }

    /// Hold the next station heard lately above the one locked (by frequency, wrapping
    /// round to the lowest; with none locked, the lowest); returns its frequency, or None
    /// with no other station heard.
    pub fn cycle(&mut self) -> Option<f64> {
        let mut c: Vec<f64> = self.candidates();
        c.sort_by(|a, b| a.total_cmp(b));
        let g = match self.f {
            Some(cur) => {
                let others: Vec<f64> = c.iter().copied().filter(|g| (g - cur).abs() > 20.0).collect();
                *others.iter().find(|&&g| g > cur).or(others.first())?
            }
            None => *c.first()?,
        };
        if self.cfg.manual {
            self.tune(g, true);
        } else {
            self.lock(g, true, 0);
        }
        Some(g)
    }

    /// Back to the pitch (a long press, after a tapped station's contact): the channel goes to
    /// the pitch and takes the station nearest it, as at the start. Only with `manual`;
    /// returns the pitch.
    pub fn home(&mut self) -> Option<f64> {
        let p = self.cfg.pitch.filter(|_| self.cfg.manual)?;
        self.tune(p, false);
        Some(p)
    }

    /// Hold the station heard lately nearest `f` (a touch on the waterfall), if one is within
    /// `tol` Hz; returns its frequency. The station already locked is only made to stay.
    pub fn pick(&mut self, f: f64, tol: f64) -> Option<f64> {
        let g = self.cands.iter().map(|c| c.0).filter(|g| (g - f).abs() <= tol).min_by(|a, b| (a - f).abs().total_cmp(&(b - f).abs()))?;
        match self.f {
            Some(cur) if (cur - g).abs() <= 20.0 => self.pinned = true,
            _ if self.cfg.manual => self.tune(g, true),
            _ => self.lock(g, true, 0),
        }
        Some(g)
    }

    /// Let go of the station and keep off its frequency for `avoid_s`; lock onto the next one,
    /// but not before `wait_s` (the detector's 1.5 s look then holds only what came after).
    pub fn next(&mut self, avoid_s: f64, wait_s: f64) {
        let t = self.t();
        if let Some(f) = self.f {
            self.avoid.push((f, t + avoid_s));
        }
        self.wait = t + wait_s;
        self.asked_next = true;
        self.f = None;
        self.pinned = false;
        self.prev_peaks.clear();
    }
}

#[cfg(test)]
mod call_tests {
    use super::is_call;

    #[test]
    fn callsign_shapes() {
        for c in ["JA2IXY", "JA2I", "8J5VO", "K1A", "W1AW", "JH6ZK/P", "DL/JA1ABC", "3D2XX", "VK2/JA1ABC/P", "JA1ABC/7", "UA2JFH"] {
            assert!(is_call(c), "{c}");
        }
        for c in ["599", "5NN", "TU", "DE", "AB", "73", "JA1ABCDE", "ABCD1", "1ABC", "JA1/", "/JA1A"] {
            assert!(!is_call(c), "{c}");
        }
    }
}
