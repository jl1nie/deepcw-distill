//! Search and pounce in the contest demo (ARRL International DX CW from Japan): we tune from one
//! W/VE runner to the next and call him as his CQ ends, against other JA stations calling him.
//!
//! The runner (`Runner`): a W/VE station as RBN heard the runners on the contest weekend
//! (`Contest::snr` with no shift, `Contest::wpm`), on our pitch within 20 Hz (we tuned to him).
//! He sends a CQ (`CQ TEST W1XX`, `TEST W1XX`, ...: one style each) or, after a QSO, a TU
//! (`TU W1XX TEST`, `TU W1XX` or `TU`: always a TU), then listens. Other JA stations (`Rival`, 1-5 waiting at first,
//! more now and then, never none) each call with probability 0.8, spread over 100 Hz either side of
//! him (each where he habitually calls, ±20 Hz; he hears through a filter 250-500 Hz wide,
//! `filter_loss`, and is no louder than +15 dB here), as our human
//! does: ready as the word that ends his over comes (`Sp::invites`), 0.1-0.3 s after its last
//! element (`REACT`), and one new to him once his call is out, or past a word gap after TU alone. He
//! hears the rest of a call begun over his own over (`HEARD_PART`). He answers once every call heard has ended, 0.2-0.4
//! s later, picking among the calls by when they began and how strong they are at his end:
//! weight exp(-(start - first)/0.25 s + SNR/6 dB) (`pick`): starting 0.25 s sooner is worth 6
//! dB. Our signal at his end and each rival's are drawn alike (8 ± 6 dB).
//!
//! The band: `BAND_RUNNERS` W/VE and `JA_RUNNERS` JA runners, and `Sp::nearby` more beside each one
//! we go to. All are `Runner`s: each has callers of his own (JA for a W/VE, W/VE for a JA) and
//! hears us if our call falls in his filter, so another than the one we called may answer; we
//! read the whole passband (`Sp::scan_band`) and work him (`Sp::answered_by_another`). JA runners
//! are no contacts and never answer us. We tune to the nearest spot not worked, and of the W/VE
//! runners heard together there call the strongest.
//!
//! We (`Sp`) know his call from the band map; what we must hear is the end of his CQ, then his
//! answer: our call and his state (`contest::STATES`), or another call. Our call goes out when
//! we judge his over has ended (`When`):
//! - `Oracle`: his over's true end plus a reaction (0.1-0.3 s), every time (no human knows it), and
//!   his answers as he sent them;
//! - `Human`: a human's ear (`demo::Human`: `HUMAN_T_DB`, 40 Hz and 6 dB, MISS 0.3, flutter 6 dB;
//!   `DISTILLCW_HUMAN` another) in place of the decoder, all else as `Peek`: he is told his call by
//!   the spot, hears every station on his pitch without being told whose it is, and judges the
//!   over's end by the same rules from the carrier he hears; he sends 0.1-0.3 s after a word that
//!   ends it (ready as it comes), else once past a word gap, and takes `HUMAN_THINK_S` over an
//!   answer;
//! - `Confirmed`: the decoder's copy says so: the over (characters with no gap of 1.2 s) holds
//!   his call, or TU alone and a word gap, and no exchange (5NN) (`Sp::invites`);
//! - `Peek`: the same, the copy completed by `StreamingDecoder::peek` while the carrier is off.
//!   Answers are read from the decoder's copy (with the peek, but `Confirmed`) except by `Oracle`.
//!
//! We send `5NN ATT` (100 W in cut numbers; `Sp::power`) when he sends our call and a state, `AGN?` once
//! when the state is missing; a QSO counts when he had answered us and the state we logged is
//! his. We move on once his TU after a QSO has been heard, after 3 calls lost or 45 s, and take 5-10 s to find the next runner.
//!
//! Arriving from a spot: when our 5-10 s of tuning end, the next runner has been on the air for
//! 5-40 s already (his CQs and QSOs with the others run from then, `Runner::step`), so we land
//! anywhere in his cycle and hear nothing he sent before. The operator zero-beats him by ear:
//! he is within 10 Hz of our pitch, where the channel sits. `Sp::alone`: no operator; the spot
//! gives his frequency to 0.1 kHz (up to 50 Hz off) and the decoder modes find him as an ear
//! does (`Ours::Find`): every station within 70 Hz of our pitch decoded at once (the skimmer),
//! he is the one whose copy holds the spotted call or a W's exchange (`is_him`); that channel
//! is kept, copy and all, and the rig is retuned to zero-beat him (the IF filter centred on him:
//! else the callers on his far side sit on its skirt). The strong QRM is placed around the
//! runner, not our pitch. The human and the oracle hear him anywhere in the passband. His call
//! is known (the spot). Not simulated:
//! the spot's delay, runners that have moved, choosing which spot to go to.

use std::str::FromStr;

use crate::contest::{self, Contest};
use crate::decoder::Error;
use crate::demo::{Fading, Keying, Pitch, Qso, Rng, Sent, World};
use crate::engine::Engine;
use crate::keying::{HIS_DB, HIS_DF, carrier as his_keying};

/// When we call (see the module's doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum When {
    /// his over's true end plus a human's reaction, every time (an ear that never fails)
    Oracle,
    /// a human's ear (`demo::Human`) on his words, the same rules as the decoder's
    Human,
    Confirmed,
    Peek,
}

impl FromStr for When {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "oracle" => Ok(When::Oracle),
            "human" => Ok(When::Human),
            "confirmed" => Ok(When::Confirmed),
            "peek" => Ok(When::Peek),
            _ => Err(format!("{s}: oracle, human, confirmed or peek")),
        }
    }
}

/// characters further apart than this are of two overs (CTC puts a word's characters out up
/// to 0.8 s apart)
const GAP_OVER_S: f64 = 1.2;
/// his carrier off this many of his units ends a word known to end his over (TEST after his
/// call, his call after TEST, ...) once the copy holds it whole: past the gap between a
/// letter's elements (1 unit), as a human who expects it sends at once. The words decide, not
/// a wait for a letter's gap (3), which the others calling 0.1-0.3 s after him would fill
/// (`his_keying` measures it at 5 ms). The peek runs from then on.
const FAST_UNITS: f64 = 1.5;
/// A human's reaction to the end he expects (he is ready as the last word comes), s.
const REACT: (f64, f64) = (0.1, 0.3);
/// A TU alone, and his way of ending not known: he may go on with his call after a word's gap (7).
/// Off this many of his units, he has not.
const SLOW_UNITS: f64 = 10.0;
/// ... and with a carrier on near his pitch, his or a caller's: had it been his, the first letter
/// of his call would have been read by now (the gap, 13 units at most, the peek after it)
const LETTER_UNITS: f64 = 24.0;
/// Where his overs are known to end in a TEST and none was read: it has ended by now all the same
/// (a word's gap and TEST's 21 units)
const TEST_UNITS: f64 = 30.0;
/// The runner takes a call begun over the end of his own over if he hears this much of it.
const HEARD_PART: f64 = 0.5;
/// his answer is waited for this long after our call while he sends (else 12 s)
const ANSWER_MAX_S: f64 = 20.0;
/// a word is final once the decoder's final copy has gone this far past its last letter, s
const FINAL_S: f64 = 0.4;
/// his unit is taken as no shorter than this (22 wpm) until it is learnt from his copy
/// (`Sp::unit_hint`): read from the carriers on his pitch it is too short when others call there,
/// and the word gap after the TU of `TU W1XX TEST` then passed for the end of his over
const UNLEARNT_UNIT_S: f64 = 1.2 / 22.0;
/// a caller's TU ends within this of the runner's exchange to him (he starts it 0.3-0.6 s
/// after); the runner's own comes after the caller's exchange, 2.5 s or more
const CALLERS_TU_S: f64 = 1.8;
/// ... and within this of the 5NN to him, when the state after it was misread
const CALLERS_TU_RST_S: f64 = 2.8;
/// With the runner's exchange to another heard, a TU this long after it is the runner's own,
/// though the caller's exchange was not copied.
const AWAIT_TU_S: f64 = 2.5;
const OUR_REACT_S: f64 = 0.05;
/// The human's ear copies half the characters of a 20 wpm signal this strong (key-down, dB in
/// 2500 Hz): the median of 391 operators in AMSAT's ZRO tests (W2RS, "The Weak-Signal Capability
/// of the Human Ear": 10 wpm digits sent three times, copied at -0.6 dB in 100 Hz = -14.6 dB in
/// 2500 Hz; twice the speed takes 3 dB more). The best quarter copied 3 dB weaker.
const HUMAN_T_DB: f64 = -12.0;
/// He takes in an answer, and sends, this long after it ends (the pileup's human: 0.6 s); the
/// perfect decoder as the pileup's
const HUMAN_THINK_S: f64 = 0.6;
const ORACLE_THINK_S: f64 = 0.3;
/// his carrier off longer than this: he is about to answer the calls he has
const LATE_S: f64 = 1.0;
/// his last word copied longer ago than this (the copy runs 0.3-0.8 s late): too late
const LATE_WORD_S: f64 = 1.8;
const STAY_S: f64 = 45.0;
/// ... or this long with next to nothing copied on his pitch (under 3 characters): too weak here,
/// covered, or gone; a running station sends something every 10 s
const NOTHING_S: f64 = 15.0;
/// The band's runners send their first over within this of the start (0-30 s left strong ones
/// silent on our pitch for half a minute)
const START_S: f64 = 6.0;
const LOSSES: u32 = 3;
/// a runner left without a QSO is not gone back to for this long, while there are others
const PASS_S: f64 = 180.0;
/// the other JA stations waiting for a runner at first, at least and at most: at peak time
/// nobody runs to an empty band
pub const RIVALS: (usize, usize) = (1, 5);

/// JA stations running for W/VE among them (an assumption), `JA_MIN_HZ` or more from the others:
/// they hear the W/VE runners badly or not at all (DISTILLCW_SP_JA: another number)
const JA_RUNNERS: usize = 15;
const JA_MIN_HZ: f64 = 150.0;
/// The runners we hear at once: within this of our pitch (the 500 Hz IF filter). Of those the
/// strongest is called.
const HEARD_HZ: f64 = 250.0;
/// How long after our call another runner's answer to it is looked for, s.
const ANSWER_S: f64 = 12.0;
/// The audio before our call the passband's skimmer starts on (its noise estimate and the
/// stations there), and how much of it is taken in a step of 0.1 s at most.
const SCAN_WARM_S: f64 = 4.0;
const SCAN_STEP_S: f64 = 0.3;
/// A runner off our pitch by less than this is the one we are on.
const OFF_HZ: f64 = 40.0;

/// Other runners put beside ours, closer than the band's own (`BAND_MIN_HZ`): this far from his pitch, Hz (inside the 500 Hz IF
/// filter, outside the channel's), and this far from each other where there is room.
/// Runners keep a few hundred Hz apart and are seldom within 100 Hz (RBN, 40 m); one or two more in
/// a 500 Hz filter is a crowded band (the user's experience), the window's default.
const NEAR_HZ: (f64, f64) = (100.0, 250.0);
const NEAR_SEP_HZ: f64 = 100.0;
/// The most of them that can be set.
pub const MAX_NEARBY: usize = 8;

/// The letters two words share in their order (the longest common subsequence).
fn common(a: &str, b: &str) -> usize {
    let mut row = vec![0usize; b.len() + 1];
    for x in a.bytes() {
        let mut diag = 0;
        for (j, y) in b.bytes().enumerate() {
            let up = row[j + 1];
            row[j + 1] = if x == y { diag + 1 } else { up.max(row[j]) };
            diag = up;
        }
    }
    row[b.len()]
}

/// The passband's skimmer beside the single decoder (`Sp::scan_band`).
struct Scan {
    e: Engine,
    ears: crate::demo::Listener,
    /// when its audio began
    t0: f64,
}

/// A signal report in a word as copied (JA stations send 599 now and then).
fn has_rst(w: &str) -> bool {
    w.contains("5NN") || w.contains("599")
}

/// Another JA station calling the runner.
struct Rival {
    /// he has heard an over of this runner: he knows how they end
    knows: bool,
    call: String,
    f: f64,
    snr_us: f64,
    snr_run: f64,
    kp: Keying,
    /// what he sends once answered
    exch: String,
}

/// A call the runner may hear: a rival's (index) or ours (None).
#[derive(Clone)]
struct Call {
    who: Option<usize>,
    t0: f64,
    t1: f64,
    snr_run: f64,
    /// its pitch at the runner, Hz from his own
    df: f64,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Who {
    Us,
    Rival(usize),
}

enum Phase {
    /// his next over (a CQ, or TU after a QSO) at `at`
    Invite { at: f64, tu: bool },
    /// listening after his inviting over ended at `te`
    Listen { te: f64, react: f64 },
    /// he answered `who` with his exchange, ending at `end`
    Answered { who: Who, end: f64, tries: u32, rival_end: Option<f64>, react: f64 },
}

pub struct Runner {
    pub call: String,
    pub qth: String,
    pub f: f64,
    snr: f64,
    kp: Keying,
    fade: Option<Fading>,
    cq: &'static str,
    tu: &'static str,
    rivals: Vec<Rival>,
    /// rivals calling him at once, at least and at most (`Sp::callers`)
    callers: Option<(usize, usize)>,
    our_snr: f64,
    /// where the rivals called him last time (Hz from his pitch), heard by us
    prev_dfs: Vec<f64>,
    /// where we call him next, if we chose (else `our_df` from `prev_dfs`)
    pub next_df: Option<f64>,
    phase: Phase,
    calls: Vec<Call>,
    /// our last call to him: its pitch from his, Hz, and its start (kept past the round)
    our_last: Option<(f64, f64)>,
    /// our transmissions already taken into account (their start)
    seen_ours: f64,
    /// he answered us and got our exchange
    pub worked_us: bool,
    /// end of his last inviting over (the truth, for the record)
    pub te: f64,
    /// on the band map (spotted)
    pub spotted: bool,
    /// his receiver's filter, Hz wide (`filter_loss`)
    pub bw: f64,
    /// a JA station running for W/VE: no contact for us, and he does not answer us
    pub ja: bool,
    /// what he sends after a caller's call
    exch: String,
    /// the runners close to him have been put on the band (`Sp::nearby`)
    crowded: bool,
}

const CQ: &[&str] = &["CQ TEST {c}", "TEST {c}", "{c} TEST", "CQ {c} TEST"];
/// After a QSO he always sends TU (one style each).
const TU: &[&str] = &["TU {c} TEST", "TU {c}", "TU"];

impl Runner {
    /// `off`: how far from our pitch he may be (Hz).
    fn new(r: &mut Rng, pitch: &Pitch, t: f64, off: f64, callers: Option<(usize, usize)>) -> Self {
        let c = Contest { snr_shift: 0.0, ..Contest::default() };
        let call = contest::wve_call(r);
        let qth = contest::state_of(r, &call);
        let exch = format!("5NN {qth}");
        // RBN's skimmers hear the runners on big antennas: as the ear of a JA station with a
        // modest one hears them, no louder than this in 2500 Hz (DISTILLCW_SP_RUN_MAX)
        let snr = c.snr(r).min(crate::demo::env_f("DISTILLCW_SP_RUN_MAX", RUN_MAX_DB));
        let kp = Keying::exact(c.wpm(r));
        let bw = FILTERS[r.below(FILTERS.len())];
        let fade = if contest::east_coast(&call) && r.random() < c.flutter {
            let fd = r.uniform(5.0, 15.0);
            Some(Fading::new(r, fd))
        } else if r.random() < 0.3 {
            None
        } else {
            let fd = r.uniform(0.05f64.ln(), 1.0f64.ln()).exp();
            Some(Fading::new(r, fd))
        };
        let f = pitch.center + r.uniform(-off, off);
        let (lo, hi) = callers.unwrap_or(RIVALS);
        let n = lo + r.below(hi - lo + 1);
        let rivals = (0..n).map(|_| Rival { knows: true, ..Rival::new(r, f) }).collect();
        let cq = CQ[r.below(CQ.len())];
        let tu = TU[r.below(TU.len())];
        let our_snr = 8.0 + 6.0 * r.normal();
        Self {
            call,
            qth,
            f,
            snr,
            kp,
            fade,
            cq,
            tu,
            rivals,
            callers,
            our_snr,
            prev_dfs: vec![],
            next_df: None,
            phase: Phase::Invite { at: t + r.uniform(0.5, 3.0), tu: false },
            calls: vec![],
            our_last: None,
            seen_ours: t,
            worked_us: false,
            te: f64::NEG_INFINITY,
            spotted: true,
            bw,
            ja: false,
            exch,
            crowded: false,
        }
    }

    /// A JA station running (strong here, as the contest demo's: an assumption), W/VE calling him.
    fn new_ja(r: &mut Rng, pitch: &Pitch, t: f64, callers: Option<(usize, usize)>) -> Self {
        let mut run = Self::new(r, pitch, t, 0.0, callers);
        run.call = Rival::new(r, 0.0).call;
        run.exch = contest::ja_exchange(&run.call);
        run.qth = String::new();
        run.ja = true;
        run.snr = r.uniform(8.0, 25.0);
        run.kp = Keying::exact(r.uniform(28.0, 34.0));
        run.fade = (r.random() < 0.7).then(|| {
            let fd = r.uniform(0.05f64.ln(), 1.0f64.ln()).exp();
            Fading::new(r, fd)
        });
        for i in 0..run.rivals.len() {
            run.rivals[i] = Rival { knows: true, ..Rival::wve(r, run.f) };
        }
        run
    }

    fn new_rival(&self, r: &mut Rng) -> Rival {
        if self.ja { Rival::wve(r, self.f) } else { Rival::new(r, self.f) }
    }

    fn who(&self) -> String {
        format!("#R{}", self.call)
    }

    /// Our VFO moved up by `dv`: he and his callers sound `dv` lower.
    fn shift(&mut self, dv: f64) {
        self.f -= dv;
        for rv in &mut self.rivals {
            rv.f -= dv;
        }
    }

    /// We tuned away: he goes on running without us (an answer to us is given up).
    fn left(&mut self, t: f64) {
        self.seen_ours = f64::INFINITY;
        self.next_df = None;
        if self.answering() == Some(Who::Us) {
            self.phase = Phase::Invite { at: t + 3.0, tu: false };
        }
    }

    fn over(&self, w: &mut World, r: &mut Rng, text: &str, t0: f64) -> f64 {
        let t1 = w.put(self.who(), text, t0, self.f, self.snr, &self.kp, self.fade.clone(), r);
        trace(|| format!("{t0:7.2}-{t1:7.2} runner {} ({:.0} dB, {:.0} wpm): {text}", self.call, self.snr, self.kp.wpm));
        t1
    }

    /// He is listening for calls after an inviting over (the truth: for `When::Oracle`).
    pub fn listening_since(&self) -> Option<f64> {
        match self.phase {
            Phase::Listen { te, .. } => Some(te),
            _ => None,
        }
    }

    /// Whom he is answering now.
    fn answering(&self) -> Option<Who> {
        match self.phase {
            Phase::Answered { who, .. } => Some(who),
            _ => None,
        }
    }

    /// Our transmissions (who empty) begun since the last look, oldest first.
    fn ours(&mut self, w: &World, t: f64) -> Vec<(f64, f64, String)> {
        let v: Vec<(f64, f64, String)> =
            w.txs.iter().filter(|x| x.who.is_empty() && x.t0 > self.seen_ours && x.t0 <= t).map(|x| (x.t0, x.t1, x.text.clone())).collect();
        if let Some(l) = v.last() {
            self.seen_ours = l.0;
        }
        v
    }

    fn step(&mut self, w: &mut World, r: &mut Rng, t: f64, my: &str) {
        match self.phase {
            Phase::Invite { at, tu } => {
                if t >= at {
                    let text = if tu { self.tu } else { self.cq }.replace("{c}", &self.call);
                    let te = self.over(w, r, &text, at);
                    // the rivals judge as we do (`Sp::invites`): those here before know how his
                    // overs end; a new one calls after his call, or past a word gap after TU
                    let words: Vec<String> = text.split_whitespace().map(String::from).collect();
                    let new = match words.iter().position(|x| *x == self.call) {
                        Some(i) => w.txs.back().map_or(te, |x| x.word_ends[i]),
                        None => te + SLOW_UNITS * 1.2 / self.kp.wpm,
                    };
                    self.enter_listen(w, r, te, new);
                }
            }
            Phase::Listen { te, react } => {
                for (t0, t1, text) in self.ours(w, t) {
                    if heard_part(t0, t1, te) >= HEARD_PART && text.split_whitespace().any(|x| x == my) {
                        let df = self.next_df.take().unwrap_or_else(|| our_df(&self.prev_dfs));
                        // outside his filter: not heard
                        if filter_loss(df, self.bw).is_infinite() {
                            continue;
                        }
                        self.our_last = Some((df, t0));
                        self.calls.push(Call { who: None, t0, t1, snr_run: self.our_snr, df });
                    }
                }
                // (he hears none of them till his own over has ended)
                let started: Vec<Call> =
                    self.calls.iter().filter(|c| c.t0 <= t && heard_part(c.t0, c.t1, te) >= HEARD_PART).map(|c| Call { t0: c.t0.max(te), ..c.clone() }).collect();
                if started.is_empty() {
                    if t >= te + 3.0 {
                        self.drop_rival_calls(w, t);
                        self.phase = Phase::Invite { at: t, tu: false };
                    }
                    return;
                }
                let last = started.iter().map(|c| c.t1).fold(0.0, f64::max);
                if t < last + react {
                    return;
                }
                // the rivals not yet begun hear him and keep quiet
                self.drop_rival_calls(w, t);
                trace(|| format!("{t:7.2} runner picks among {:?}", started.iter().map(|c| (c.who, (c.t0 * 100.0).round() / 100.0, c.snr_run.round(), c.df.round())).collect::<Vec<_>>()));
                let heard: Vec<Call> = started
                    .iter()
                    .map(|c| Call { snr_run: c.snr_run - filter_loss(c.df, self.bw), ..c.clone() })
                    .collect();
                let Some(c) = pick(r, &heard) else {
                    self.phase = Phase::Invite { at: t, tu: false };
                    return;
                };
                let (who, call) = match c.who {
                    None => (Who::Us, my.to_string()),
                    Some(i) => (Who::Rival(i), self.rivals[i].call.clone()),
                };
                let end = self.over(w, r, &format!("{call} {}", self.exch), t);
                self.phase = Phase::Answered { who, end, tries: 1, rival_end: None, react: r.uniform(0.2, 0.4) };
            }
            Phase::Answered { who: Who::Rival(i), end, tries, rival_end, react } => match rival_end {
                None => {
                    let a = end + r.uniform(0.3, 0.6);
                    let rv = &self.rivals[i];
                    let e = w.put(format!("#C{}", rv.call), &rv.exch.clone(), a, rv.f, rv.snr_us, &rv.kp.clone(), None, r);
                    self.phase = Phase::Answered { who: Who::Rival(i), end, tries, rival_end: Some(e), react };
                }
                Some(e) if t >= e + react => {
                    self.rivals.remove(i);
                    self.phase = Phase::Invite { at: t, tu: true };
                }
                _ => {}
            },
            Phase::Answered { who: Who::Us, end, tries, react, .. } => {
                let ours: Vec<(f64, f64, String)> = self.ours(w, t).into_iter().filter(|x| x.0 >= end - 0.2).collect();
                if let Some((_, t1, text)) = ours.last() {
                    let (t1, text) = (*t1, text.clone());
                    // wait for it to end
                    self.phase = Phase::Answered { who: Who::Us, end: t1.max(end), tries, rival_end: Some(t1), react };
                    if has_rst(&text) {
                        self.worked_us = true;
                    }
                    let _ = text;
                    return;
                }
                if let Phase::Answered { rival_end: Some(t1), .. } = self.phase {
                    // our last word has gone out: answer it
                    if t >= t1 + react {
                        if self.worked_us {
                            self.phase = Phase::Invite { at: t, tu: true };
                        } else {
                            let e = self.over(w, r, &format!("5NN {}", self.qth), t);
                            self.phase = Phase::Answered { who: Who::Us, end: e, tries: tries + 1, rival_end: None, react };
                        }
                    }
                    return;
                }
                if t >= end + 3.0 {
                    if tries < 2 {
                        let e = self.over(w, r, &format!("{my} 5NN {}", self.qth), t);
                        self.phase = Phase::Answered { who: Who::Us, end: e, tries: tries + 1, rival_end: None, react };
                    } else {
                        self.phase = Phase::Invite { at: t, tu: false };
                    }
                }
            }
        }
    }

    fn enter_listen(&mut self, w: &mut World, r: &mut Rng, te: f64, new: f64) {
        self.te = te;
        // a new one now and then, and never none waiting (DISTILLCW_SP_EMPTY=1: may be none)
        // the least number set, he may be left with none (0) and has that many at least
        let never_none = self.callers.is_none() && std::env::var("DISTILLCW_SP_EMPTY").map_or(true, |v| v != "1");
        if r.random() < 0.3 || (self.rivals.is_empty() && never_none) {
            let rv = self.new_rival(r);
            self.rivals.push(rv);
        }
        self.prev_dfs = self.calls.iter().filter(|c| c.who.is_some()).map(|c| c.df).collect();
        self.calls.clear();
        let (lo, hi) = self.callers.unwrap_or((0, usize::MAX));
        while self.rivals.len() < lo {
            let rv = self.new_rival(r);
            self.rivals.push(rv);
        }
        let n = self.rivals.len();
        for (i, rv) in self.rivals.iter().enumerate() {
            // those left are all needed for the least number, or the most call already
            let needed = self.calls.len() + (n - i) <= lo;
            if self.calls.len() >= hi || (r.random() >= 0.8 && !needed) {
                continue;
            }
            let t0 = if rv.knows { te } else { new } + r.uniform(REACT.0, REACT.1);
            let text = if r.random() < 0.1 { format!("{0} {0}", rv.call) } else { rv.call.clone() };
            // each where he habitually calls, give or take 20 Hz
            let f = rv.f + r.uniform(-JITTER_HZ, JITTER_HZ);
            let t1 = w.put(format!("#C{}", rv.call), &text, t0, f, rv.snr_us, &rv.kp.clone(), None, r);
            self.calls.push(Call { who: Some(i), t0, t1, snr_run: rv.snr_run, df: f - self.f });
        }
        self.rivals.iter_mut().for_each(|x| x.knows = true);
        self.phase = Phase::Listen { te, react: r.uniform(0.2, 0.4) };
    }

    /// The calls to him not begun by t are not sent (his own rivals' only: the other runners'
    /// callers go on).
    fn drop_rival_calls(&mut self, w: &mut World, t: f64) {
        for c in self.calls.iter().filter(|c| c.t0 > t) {
            let Some(rv) = c.who.and_then(|i| self.rivals.get(i)) else { continue };
            let who = format!("#C{}", rv.call);
            w.txs.retain(|x| !(x.who == who && x.t0 == c.t0));
        }
        self.calls.retain(|c| c.t0 <= t);
    }
}

impl Rival {
    fn new(r: &mut Rng, f: f64) -> Self {
        let call = contest::ja_call(r).0;
        let exch = format!("TU {}", contest::ja_exchange(&call));
        Self { call, f: f + r.uniform(-SPREAD_HZ, SPREAD_HZ), snr_us: r.uniform(5.0, 30.0), snr_run: 8.0 + 6.0 * r.normal(), kp: Keying::exact(r.uniform(24.0, 34.0)), exch, knows: false }
    }

    /// A W/VE station calling a JA one.
    fn wve(r: &mut Rng, f: f64) -> Self {
        let c = Contest { snr_shift: 0.0, ..Contest::default() };
        let call = contest::wve_call(r);
        let exch = format!("TU 5NN {}", contest::state_of(r, &call));
        Self { call, f: f + r.uniform(-SPREAD_HZ, SPREAD_HZ), snr_us: c.snr(r).min(RUN_MAX_DB), snr_run: 8.0 + 6.0 * r.normal(), kp: Keying::exact(c.wpm(r)), exch, knows: false }
    }
}

/// How much of a call from t0 to t1 is heard by one whose own over ends at te.
fn heard_part(t0: f64, t1: f64, te: f64) -> f64 {
    ((t1 - t0.max(te)) / (t1 - t0)).max(0.0)
}

fn trace(f: impl FnOnce() -> String) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("DISTILLCW_SP_TRACE").is_ok()) {
        eprintln!("{}", f());
    }
}

/// A runner no louder than this, dB in 2500 Hz.
const RUN_MAX_DB: f64 = 15.0;
/// The runners' receive filters, Hz wide (one each; an assumption).
const FILTERS: [f64; 4] = [250.0, 300.0, 400.0, 500.0];
/// Where we call, Hz from him at most: inside the flat middle of the narrowest filter.
const OUR_MAX_DF: f64 = 60.0;

/// A call `df` Hz from him through his filter `bw` wide: no loss over its middle 60%, then down
/// to 15 dB at its edge; outside it, not heard.
fn filter_loss(df: f64, bw: f64) -> f64 {
    let (flat, edge) = (0.3 * bw, 0.5 * bw);
    let d = df.abs();
    if d <= flat {
        0.0
    } else if d <= edge {
        15.0 * (d - flat) / (edge - flat)
    } else {
        f64::INFINITY
    }
}

/// The runner's pick: earlier and stronger calls weigh more; one under -6 dB is not heard.
const SEP_HZ: f64 = 40.0;
/// the callers spread themselves over ±this from his pitch (each where he habitually calls)
const SPREAD_HZ: f64 = 100.0;
/// ... give or take this each call (so a pitch clear of where a caller was by `SEP_HZ` may not
/// be the next time: the machine keeps this much more away)
const JITTER_HZ: f64 = 20.0;
const SEP_DB: f64 = 6.0;
/// what a call heard nowhere clear is worth to him against one heard clear all through
const MASKED: f64 = 0.15;

/// Where we call him, Hz from his pitch, from callers heard there (pitch from him, weight), as a
/// contester does: on his pitch when nobody was heard within `SEP_HZ` of it; else the pitch
/// nearest him, within ±`OUR_MAX_DF`, with the least weight heard within `SEP_HZ` (he tells
/// calls that far apart). `DISTILLCW_SP_SPREAD=0`: always on his pitch.
fn place(heard: &[(f64, f64)]) -> f64 {
    if std::env::var("DISTILLCW_SP_SPREAD").is_ok_and(|v| v == "0") {
        return 0.0;
    }
    let n = (OUR_MAX_DF / 10.0) as i32;
    let mut cands: Vec<f64> = (-n..=n).map(|k| 10.0 * k as f64).collect();
    cands.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    let cost = |df: f64| heard.iter().filter(|h| (h.0 - df).abs() < SEP_HZ).map(|h| h.1).sum::<f64>();
    let mut best = (f64::INFINITY, 0.0);
    for df in cands {
        let c = cost(df);
        if c < best.0 - 1e-9 {
            best = (c, df);
        }
    }
    best.1
}

/// `place` from the pitches of the callers heard last time (the perfect ear's and our human's)
fn our_df(prev: &[f64]) -> f64 {
    place(&prev.iter().map(|&p| (p, 1.0)).collect::<Vec<_>>())
}

fn pick(r: &mut Rng, calls: &[Call]) -> Option<Call> {
    // he takes the call he copies whole: a call is lost while another is sent with it within
    // `SEP_HZ` and not `SEP_DB` weaker (as for our human: `demo::Human`'s 40 Hz and 6 dB). From
    // the end of the last such overlap (its start when there is none) the rest is clear: the
    // sooner that comes and the more of the call it holds, the likelier he takes it. A call
    // away from the others is clear from its start (the first to call wins); in a pile on one
    // pitch, the one sent on after the others (late, or slow) is.
    let clear: Vec<(f64, f64)> = calls
        .iter()
        .map(|c| {
            let tc = calls
                .iter()
                .filter(|d| !std::ptr::eq(c, *d) && d.t0 < c.t1 && c.t0 < d.t1 && (d.df - c.df).abs() < SEP_HZ && d.snr_run > c.snr_run - SEP_DB)
                .map(|d| d.t1.min(c.t1))
                .fold(c.t0, f64::max);
            (tc, (c.t1 - tc) / (c.t1 - c.t0).max(1e-3))
        })
        .collect();
    let first = clear.iter().map(|x| x.0).fold(f64::INFINITY, f64::min);
    let wts: Vec<f64> = calls
        .iter()
        .zip(&clear)
        .map(|(c, &(tc, frac))| if c.snr_run < -6.0 { 0.0 } else { (-(tc - first) / 0.25 + c.snr_run / 6.0).exp() * (MASKED + (1.0 - MASKED) * frac) })
        .collect();
    let sum: f64 = wts.iter().sum();
    if sum <= 0.0 {
        return None;
    }
    let mut u = r.random() * sum;
    for (c, w) in calls.iter().zip(&wts) {
        if u < *w {
            return Some(c.clone());
        }
        u -= w;
    }
    calls.last().cloned()
}

#[derive(Debug, Default, Clone)]
pub struct Stats {
    /// runners tuned to
    pub runners: usize,
    pub calls: usize,
    /// the runner answered us
    pub wins: usize,
    /// QSOs logged right (he answered us, his state as logged)
    pub qsos: usize,
    /// QSOs logged although he had answered another
    pub busts: usize,
    /// QSOs logged with the wrong state (lost in log checking)
    pub exch_wrong: usize,
    /// our call's start after his over's true end, s
    pub delays: Vec<f64>,
    /// calls sent while he was not listening (too early or too late)
    pub off_turn: usize,
    /// inviting overs ending while we were waiting for one
    pub chances: usize,
    /// AGN? sent (his answer held our call but no state); given up after it with none again
    pub agn: usize,
    pub no_state: usize,
    /// his answers to us logged with his state as heard in his QSOs with others (`his_state`):
    /// the answer lacked it, or held another
    pub state_heard: usize,
    /// overs where his call was read from a part of it, completed by parts heard before
    /// (`mend_call`)
    pub call_mended: usize,
    /// he answered us and we never read our call in it (lost by time, or taken for another's)
    pub missed_answer: usize,
    /// time spent tuning, hunting, calling (to his answer read), logged (to his TU), s; and
    /// how the stays with runners ended: a QSO, 3 losses, 45 s
    pub time_in: [f64; 4],
    pub left: [usize; 3],
    pub last_listen: f64,
    /// the machine: runners it did not find in `FIND_S`, found on another's carrier (15 Hz or
    /// more from his), and the time to find him, s
    pub not_found: usize,
    /// tuning: runners found already worked once their call was heard (a dupe, passed by)
    pub dupes_passed: usize,
    pub wrong_lock: usize,
    /// QSOs with a runner who answered our call to another
    pub others: usize,
    /// runners left because nothing was copied of them
    pub silent: usize,
    pub find_s: Vec<f64>,
}

enum Ours {
    Tuning { until: f64 },
    /// tuned to the spot (the decoder modes): looking for his carrier near our pitch
    Find,
    Hunt,
    /// our call went out, ending at `end`
    Calling { end: f64, agn: bool },
    /// our exchange went out, ending at `end`: the QSO as logged
    Logged { end: f64 },
}

/// A character copied, with its stream time.
#[derive(Clone, Debug)]
struct Ch {
    t: f64,
    c: char,
}

pub struct Sp {
    pub world: World,
    pub when: When,
    /// the machine works alone: no operator zero-beats the runner, it finds him by his call
    /// (`Ours::Find`) and zero-beats him (`World::retune`); else he is zero-beaten, within
    /// `ZERO_BEAT_HZ` of our pitch
    pub alone: bool,
    /// Other stations calling a runner at once, at least and at most (least <= most); set it
    /// before the first `audio`. None: `RIVALS` wait at first, and those who join later call
    /// too, however many, never none.
    pub callers: Option<(usize, usize)>,
    /// Other W/VE runners put 70-250 Hz from the one we are on, besides the band's own, at least
    /// and at most (least <= most); their own draws, so the band is the same whatever this is;
    /// (0, 0): none.
    pub nearby: (usize, usize),
    /// the passband read beside the single decoder (the machine), and its words of the last 25 s
    scan: Option<Scan>,
    scanned: Vec<crate::demo::Token>,
    last_rx: Vec<f32>,
    near_r: Rng,
    /// what we send for our power
    pub power: String,
    pub my: String,
    pub runner: Option<Runner>,
    /// the other runners on the band (`BAND_HZ` from 7.000 MHz), running whether we listen or
    /// not; our VFO (Hz above 7.000 MHz, where our pitch sits) moves among them
    band: Vec<Runner>,
    pub vfo: f64,
    /// how we find the next runner: from the spots (the band map: the nearest one not worked)
    /// or, `tune`, by tuning up the band (down at its top) to the next one, whose call is heard
    /// before we know he is worked
    pub tune: bool,
    sweep: f64,
    /// tuning to a runner: VFO from, to, from when to when, and his call
    tuning: Option<(f64, f64, f64, f64, String)>,
    /// runners left without a QSO, and when (`PASS_S`)
    passed: Vec<(String, f64)>,
    pub stats: Stats,
    /// what we sent, and the QSOs logged (`ok`: he had answered us; `exch_ok`: his state)
    pub sends: Vec<Sent>,
    pub log: Vec<Qso>,
    kp: Keying,
    r: Rng,
    ours: Ours,
    since: f64,
    losses: u32,
    copied: Vec<Ch>,
    /// the last word of his inviting overs so far (this runner)
    end_word: [Option<String>; 2],
    /// his state as heard in his exchanges with the others ("JA1XX 5NN MA"), and how many times
    /// running the same: his answer to us that lacks it (or holds another, when this one was
    /// heard twice) is logged with it, as an operator who listened before calling does.
    /// DISTILLCW_SP_STATE=0: not used
    his_state: Option<(String, usize)>,
    /// the over last taken into `his_state` (its start, or its end by ear)
    noted_before: f64,
    /// which letters of his call have been heard, over by over: under fading an over gives a
    /// part of it ("W1A", "1AW"), and the parts heard put together complete it; from then a
    /// part of it heard is his call (`mend_call`). DISTILLCW_SP_CALL=0: not used
    call_seen: Vec<bool>,
    /// `call_mended` counted once an over (by the over's `done_before`)
    mended_before: f64,
    /// the hunt's last look, and every look since the chance began (trace)
    why: String,
    whys: Vec<String>,
    /// his unit from each of his overs copied whole (`learn_unit`), and the last over used
    units: Vec<f64>,
    unit_over: f64,
    /// the machine's map of where others call him: power per `PILE_BIN` Hz from his pitch over
    /// ±`PILE_HZ`, summed from our receiver's audio while he listens; and when it was last added to
    pile: Vec<f64>,
    pile_t: f64,
    /// `Ours::Find`: what each channel near our pitch has copied (channel id)
    heard: std::collections::HashMap<u64, Vec<Ch>>,
    /// a chance being watched (trace)
    chance: Option<f64>,
    /// the human's ear (`When::Human`)
    ear: crate::demo::Human,
    /// `When::Human`: what he is taking in, and when he acts on it: an answer (`Calling`; the
    /// over as he heard it), or the runner's TU (`Logged`)
    think: Option<(f64, (Vec<String>, f64, f64))>,
    /// `When::Human`: the over he calls on ended then, as he heard it
    ended: f64,
    /// when we came to this runner: nothing sent before is heard
    came: f64,
    /// another was answered at this time: wait for his exchange before the runner's TU
    await_exch: Option<f64>,
    /// the decoder's copy is final up to this stream time
    confirmed_until: f64,
    /// overs ending before this were dealt with (called on, or before our last transmission)
    done_before: f64,
    /// `When::Oracle`: the over we called on, and our reaction to the current one
    human: (f64, f64),
    t: f64,
}


/// The band (40 m in ARRL DX from Japan): W/VE runners from 7.000 MHz up, most below 7.030
/// (the CW segment of the JA band plan; W/VE Extras from 7.000, Generals from 7.025), fewer to
/// 7.045; `BAND_RUNNERS` of them at peak time, no two closer than `BAND_MIN_HZ`.
const BAND_HZ: f64 = 45_000.0;
const BAND_DENSE_HZ: f64 = 30_000.0;
const BAND_RUNNERS: usize = 60;
const BAND_MIN_HZ: f64 = 300.0;
/// Tuning to the next runner: a second or two to start and settle, then this many seconds a
/// kHz (turning the knob past the stations between); a spot's click is instant (the settling
/// only).
const TUNE_S_PER_KHZ: f64 = 0.6;
const TUNE_SETTLE_S: (f64, f64) = (1.0, 2.0);
/// How many runners are spotted (the band map shows them), the rest found only by tuning.
const SPOTTED: f64 = 0.85;

/// The spot's rounding (0.1 kHz): how far from our pitch the runner is once tuned to it
/// (`Sp::alone`) ...
const SPOT_HZ: f64 = 50.0;
/// ... and once the operator has zero-beaten him by ear.
const ZERO_BEAT_HZ: f64 = 10.0;
/// Where the machine looks for him: the stations within this of our pitch.
const FIND_HZ: f64 = 70.0;
/// It gives up after this long.
const FIND_S: f64 = STAY_S;

/// The machine's pile map: bins of `PILE_BIN` Hz over ±`PILE_HZ` from his pitch.
const PILE_BIN: f64 = 5.0;
const PILE_HZ: f64 = 200.0;
const PILE_N: usize = (PILE_HZ / PILE_BIN) as usize;

/// Power in the receiver's audio `x` (at FS) per pile bin around `f`: a Hann-windowed DFT at
/// each bin's centre (the 0.5 s window resolves 2 Hz).
fn pile_spectrum(x: &[f32], f: f64) -> Vec<f64> {
    let n = x.len();
    let w: Vec<f64> = (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()).collect();
    (0..=2 * PILE_N)
        .map(|k| {
            let hz = f + (k as f64 - PILE_N as f64) * PILE_BIN;
            let wk = 2.0 * std::f64::consts::PI * hz / crate::FS as f64;
            let (mut re, mut im) = (0.0, 0.0);
            for (i, (&v, &h)) in x.iter().zip(&w).enumerate() {
                let a = v as f64 * h;
                re += a * (wk * i as f64).cos();
                im -= a * (wk * i as f64).sin();
            }
            (re * re + im * im) / n as f64
        })
        .collect()
}

/// Where the machine calls: `place` from its pile map (each bin's count of peaks heard while he
/// listened).
fn pile_df(pile: &[f64]) -> f64 {
    place(&pile.iter().enumerate().filter(|x| *x.1 > 0.0).map(|(i, &p)| ((i as f64 - PILE_N as f64) * PILE_BIN, p)).collect::<Vec<_>>())
}

/// When the channel last heard a carrier (anyone's: 8 dB over the floor of its last 8 s).
pub(crate) fn last_signal(ch: &crate::engine::Channel) -> f64 {
    let n = 8 * crate::FS as usize / crate::steer::FINE;
    let k = ch.fine.len().saturating_sub(n);
    let mut p: Vec<f32> = ch.fine.iter().skip(k).map(|x| x.1).collect();
    if p.len() < 100 {
        return f64::NEG_INFINITY;
    }
    p.sort_by(f32::total_cmp);
    let thr = p[p.len() / 5] * 6.3;
    ch.fine.iter().skip(k).rev().find(|x| x.1 > thr).map_or(f64::NEG_INFINITY, |x| x.0)
}

/// How far from the channel's frequency, Hz, and how far from his level, dB, a carrier is still his.

impl Sp {
    pub fn new(seed: u64, my: &str, wpm: f64, when: When) -> Self {
        // the QRM is the band itself (the other runners and their callers), not the run demo's
        // JA stations placed around us
        let world = World::with_contest(seed, my, 0.0, 0, 0, vec![], Pitch::single(), Some(Contest { qrm: 0.0, ..Contest::default() }));
        Self {
            world,
            when,
            alone: false,
            callers: None,
            nearby: (0, 0),
            scan: None,
            scanned: vec![],
            last_rx: vec![],
            near_r: Rng::new(seed ^ 0x4e_a4b1),
            power: Contest::default().power,
            my: my.into(),
            runner: None,
            band: vec![],
            vfo: 0.0,
            tune: false,
            sweep: 1.0,
            tuning: None,
            passed: vec![],
            stats: Stats::default(),
            sends: vec![],
            log: vec![],
            kp: Keying::exact(wpm),
            r: Rng::new(seed ^ 0x5a_9e11),
            ours: Ours::Tuning { until: 1.0 },
            since: 0.0,
            losses: 0,
            copied: vec![],
            end_word: [None, None],
            his_state: None,
            noted_before: f64::NEG_INFINITY,
            call_seen: vec![],
            mended_before: f64::NEG_INFINITY,
            why: String::new(),
            whys: vec![],
            units: vec![],
            unit_over: f64::NEG_INFINITY,
            pile: vec![0.0; 2 * PILE_N + 1],
            pile_t: f64::NEG_INFINITY,
            heard: Default::default(),
            chance: None,
            await_exch: None,
            // the perfect decoder: every character of his, whatever its level or what is over it
            ear: if when == When::Oracle {
                crate::demo::Human { t: -1e9, sep: 0.0, cap: 0.0, miss: 0.0, flutter: 0.0 }
            } else {
                std::env::var("DISTILLCW_HUMAN").ok().and_then(|v| crate::demo::Human::parse(&v)).unwrap_or(crate::demo::Human { t: HUMAN_T_DB, sep: 40.0, cap: 6.0, miss: 0.3, flutter: 6.0 })
            },
            think: None,
            came: 0.0,
            ended: 0.0,
            confirmed_until: 0.0,
            done_before: 0.0,
            human: (f64::NEG_INFINITY, 0.3),
            t: 0.0,
        }
    }

    pub fn t(&self) -> f64 {
        self.t
    }

    /// The runners on the band (`BAND_HZ`), each already running (his first over within 30 s),
    /// and the first one to go to.
    fn make_band(&mut self) {
        let mut fs: Vec<f64> = vec![];
        while fs.len() < BAND_RUNNERS {
            let f = if self.r.random() < 0.7 { self.r.uniform(0.0, BAND_DENSE_HZ) } else { self.r.uniform(BAND_DENSE_HZ, BAND_HZ) };
            if fs.iter().all(|&g| (g - f).abs() >= BAND_MIN_HZ) {
                fs.push(f);
            }
        }
        fs.sort_by(f64::total_cmp);
        self.vfo = 0.0;
        for fa in fs {
            let mut run = Runner::new(&mut self.r, &self.world.pitch, 0.0, 0.0, self.callers);
            run.shift(-(fa - self.vfo));
            run.phase = Phase::Invite { at: self.r.uniform(0.0, START_S), tu: false };
            run.seen_ours = f64::INFINITY;
            run.spotted = self.r.random() < SPOTTED;
            self.band.push(run);
        }
        let n = crate::demo::env_f("DISTILLCW_SP_JA", JA_RUNNERS as f64) as usize;
        let mut ja = 0;
        while ja < n {
            let f = if self.near_r.random() < 0.7 { self.near_r.uniform(0.0, BAND_DENSE_HZ) } else { self.near_r.uniform(BAND_DENSE_HZ, BAND_HZ) };
            if self.band.iter().all(|x| (self.fa(x) - f).abs() >= JA_MIN_HZ) {
                let at = self.near_r.uniform(0.0, START_S);
                self.add_near(f, true, at);
                ja += 1;
            }
        }
        self.next_runner(0.0);
    }

    /// One more runner on the band, `fa` Hz above 7.000 MHz, his first over at `at`.
    fn add_near(&mut self, fa: f64, ja: bool, at: f64) {
        let mut run = if ja {
            Runner::new_ja(&mut self.near_r, &self.world.pitch, 0.0, self.callers)
        } else {
            Runner::new(&mut self.near_r, &self.world.pitch, 0.0, 0.0, self.callers)
        };
        run.shift(-(fa - self.vfo));
        run.phase = Phase::Invite { at, tu: false };
        run.seen_ours = f64::INFINITY;
        run.spotted = ja || self.near_r.random() < SPOTTED;
        run.crowded = true;
        self.band.push(run);
    }

    /// The runners beside the one at `fa` (`Sp::nearby`), put on the band the first time we go
    /// to him; they stay there, spotted and worked as the others are.
    fn crowd(&mut self, call: &str, fa: f64, t: f64) {
        let (lo, hi) = self.nearby;
        let Some(run) = self.band.iter_mut().find(|x| x.call == call && !x.crowded) else { return };
        run.crowded = true;
        if hi == 0 {
            return;
        }
        for _ in 0..lo + self.near_r.below(hi - lo + 1) {
            for _ in 0..50 {
                let side = if self.near_r.random() < 0.5 { -1.0 } else { 1.0 };
                let f = fa + side * self.near_r.uniform(NEAR_HZ.0, NEAR_HZ.1);
                if self.band.iter().all(|x| (self.fa(x) - f).abs() >= NEAR_SEP_HZ) {
                    let ja = self.near_r.random() < JA_RUNNERS as f64 / (JA_RUNNERS + BAND_RUNNERS) as f64;
                    let at = t + self.near_r.uniform(0.0, 5.0);
                    self.add_near(f, ja, at);
                    break;
                }
            }
        }
    }

    /// The frequency we are on, kHz (7000 + our VFO; the runner we are on is within
    /// `ZERO_BEAT_HZ` of it).
    pub fn freq_khz(&self) -> f64 {
        7000.0 + self.vfo / 1000.0
    }

    /// Where a runner is on the band, Hz above 7.000 MHz.
    fn fa(&self, run: &Runner) -> f64 {
        run.f - self.world.pitch.center + self.vfo
    }

    /// The VFO to `v`: every station moves by as much.
    fn retune_to(&mut self, v: f64) {
        let dv = v - self.vfo;
        if dv == 0.0 {
            return;
        }
        self.vfo = v;
        self.world.shift(dv);
        for run in self.band.iter_mut().chain(self.runner.as_mut()) {
            run.shift(dv);
        }
    }

    /// Choose the next runner and start tuning to him: from the spots the nearest one spotted
    /// and not in our log, nor just left without a QSO (`PASS_S`); tuning, the next one up the band (down once at its top), worked or not
    /// (his call tells).
    fn next_runner(&mut self, t: f64) {
        let worked = |c: &str, log: &[Qso]| log.iter().any(|q| q.call == c);
        let fas: Vec<(f64, String, bool)> = self.band.iter().filter(|r| !r.ja).map(|r| (self.fa(r), r.call.clone(), r.spotted)).collect();
        let pick = if self.tune {
            let ahead = |dir: f64| fas.iter().filter(|x| (x.0 - self.vfo) * dir > BAND_MIN_HZ / 2.0).min_by(|a, b| ((a.0 - self.vfo) * dir).total_cmp(&((b.0 - self.vfo) * dir))).cloned();
            match ahead(self.sweep) {
                Some(x) => Some(x),
                None => {
                    self.sweep = -self.sweep;
                    ahead(self.sweep)
                }
            }
        } else {
            let passed = |c: &str| self.passed.iter().any(|p| p.0 == c && t - p.1 < PASS_S);
            let near = |all: bool, again: bool| fas.iter().filter(|x| (all || x.2) && !worked(&x.1, &self.log) && (again || !passed(&x.1))).min_by(|a, b| (a.0 - self.vfo).abs().total_cmp(&(b.0 - self.vfo).abs())).cloned();
            near(false, false).or_else(|| near(true, false)).or_else(|| near(true, true))
        };
        let Some((mut fa, mut call, _)) = pick else {
            self.ours = Ours::Tuning { until: t + 10.0 };
            return;
        };
        self.crowd(&call, fa, t);
        // of the runners heard together there, the strongest (a spot shows how strong he is)
        if !self.tune {
            let worked = |c: &str| self.log.iter().any(|q| q.call == c);
            let passed = |c: &str| self.passed.iter().any(|p| p.0 == c && t - p.1 < PASS_S);
            let best = self.band.iter().filter(|x| !x.ja && (x.spotted || x.call == call) && (self.fa(x) - fa).abs() <= HEARD_HZ && !worked(&x.call) && !passed(&x.call)).max_by(|a, b| a.snr.total_cmp(&b.snr));
            if let Some(x) = best {
                (fa, call) = (self.fa(x), x.call.clone());
            }
        }
        // zero-beaten by the operator (or, alone, as the spot rounds it)
        let off = if self.alone { SPOT_HZ } else { ZERO_BEAT_HZ };
        let to = fa + self.r.uniform(-off, off);
        let settle = self.r.uniform(TUNE_SETTLE_S.0, TUNE_SETTLE_S.1);
        let dur = settle + if self.tune { TUNE_S_PER_KHZ * (to - self.vfo).abs() / 1000.0 } else { 0.0 };
        // from a spot the rig jumps there at once (a click on the band map); tuning, the band
        // slides by
        let from = if self.tune { self.vfo } else { to };
        self.tuning = Some((from, to, t, t + dur, call));
        self.ours = Ours::Tuning { until: t + dur };
    }

    /// Advance 0.1 s: the receiver audio and our sidetone (as `Demo::audio`).
    pub fn audio(&mut self) -> (Vec<f32>, Vec<f32>) {
        self.t = ((self.t + 0.1) * 10.0).round() / 10.0;
        if self.band.is_empty() && self.runner.is_none() {
            self.make_band();
        }
        // tuning: the VFO moves on to him over the tuning time (the band slides by)
        if let Some((from, to, t0, t1, _)) = self.tuning.clone() {
            let k = ((self.t - t0) / (t1 - t0).max(0.1)).clamp(0.0, 1.0);
            self.retune_to(from + (to - from) * k);
        }
        for run in &mut self.band {
            run.step(&mut self.world, &mut self.r, self.t, &self.my);
        }
        if let Some(run) = self.runner.as_mut() {
            let te = run.te;
            run.step(&mut self.world, &mut self.r, self.t, &self.my);
            if run.te != te && matches!(self.ours, Ours::Hunt) {
                self.stats.chances += 1;
                self.chance = Some(run.te);
            }
        }
        let (rx, side) = self.world.advance(self.t);
        self.last_rx.extend_from_slice(&rx);
        (rx, side)
    }

    fn send(&mut self, text: &str, t0: f64) -> f64 {
        self.done_before = t0;
        self.think = None;
        if text == self.my {
            if let Some(run) = self.runner.as_ref() {
                let f = run.f + run.next_df.unwrap_or_else(|| our_df(&run.prev_dfs));
                for x in self.band.iter_mut().filter(|x| !x.ja && filter_loss(f - x.f, x.bw).is_finite()) {
                    x.next_df = Some(f - x.f);
                    if x.seen_ours.is_infinite() {
                        x.seen_ours = t0 - 0.01;
                    }
                }
            }
        }
        let t1 = self.world.send_own(text, t0, &self.kp);
        self.sends.push(Sent { t: t0, t1, text: text.into() });
        trace(|| format!("{t0:7.2}-{t1:7.2} we: {text}"));
        t1
    }

    /// Our last call to the runner on: its pitch from his, Hz (we move away from the others
    /// calling him), and when it went out.
    pub fn our_call(&self) -> Option<(f64, f64)> {
        self.runner.as_ref()?.our_last
    }

    /// The decoder's characters since the last look, and with `peek` what its peek adds while
    /// the carrier is off.
    /// The human's come from his ear instead (`World::ear_chars`): every station on the runner's
    /// pitch, as the decoder's channel holds them, never whose they are.
    fn read(&mut self, e: &mut Engine, peek: bool) -> Result<Vec<Ch>, Error> {
        if self.when == When::Human {
            let f = self.world.pitch.center;
            let deaf = self.deaf();
            let after = self.came.max(self.t - 20.0);
            self.copied = self.world.ear_chars(&self.ear, f, HIS_DF as f64, self.t, after, &deaf).into_iter().map(|(t, c)| Ch { t, c }).collect();
            self.confirmed_until = self.t;
            self.learn_unit();
            return Ok(self.copied.clone());
        }
        let Some(ch) = e.channels.first_mut() else { return Ok(vec![]) };
        if ch.dec.events.is_none() {
            ch.dec.events = Some(vec![]);
        }
        let evs = std::mem::take(ch.dec.events.as_mut().unwrap());
        for ev in evs {
            if let Some(c) = ev.ch.chars().next() {
                self.copied.push(Ch { t: ch.frame_time(ev.frame), c });
            }
        }
        self.confirmed_until = ch.frame_time(ch.dec.frames_out);
        let keep = self.t - 20.0;
        self.copied.retain(|x| x.t >= keep);
        self.learn_unit();
        let hint = self.unit_hint();
        let mut all = self.copied.clone();
        if peek && his_keying(ch, hint).is_some_and(|(off, unit)| off >= FAST_UNITS * unit) {
            let end = ch.dec.heard_end_frame();
            for ev in ch.dec.peek()? {
                if ev.frame < end {
                    if let Some(c) = ev.ch.chars().next() {
                        all.push(Ch { t: ch.frame_time(ev.frame), c });
                    }
                }
            }
        }
        Ok(all)
    }

    /// How long after we decide to send an answer it goes out (the human's `think` is over).
    fn react(&self) -> f64 {
        if self.when == When::Human { 0.0 } else { OUR_REACT_S }
    }

    /// When our receiver is muted: each of our transmissions and the break-in after it.
    fn deaf(&self) -> Vec<(f64, f64)> {
        let brk = crate::demo::break_in_s();
        self.sends.iter().rev().take(6).map(|s| (s.t, s.t1 + brk)).collect()
    }

    /// His carrier off for how long, s, and his unit (`keying::carrier`): from the channel, or by
    /// the human's ear with the same rule (a carrier within `HIS_DF` of the pitch and `HIS_DB` of
    /// his strength is his), the unit learnt from the copy alike.
    fn his_carrier(&self, e: &Engine) -> Option<(f64, f64)> {
        let hint = self.unit_hint();
        if self.when == When::Human {
            let level = self.runner.as_ref()?.snr;
            let last = self.world.ear_carrier(&self.ear, self.world.pitch.center, HIS_DF as f64, level, HIS_DB as f64, self.t, &self.deaf())?;
            return Some((self.t - last, hint.unwrap_or(UNLEARNT_UNIT_S)));
        }
        e.channels.first().and_then(|c| his_keying(c, hint))
    }

    /// His unit from each over of his copied (final copy) so far (his CQ or TU: only his call,
    /// CQ, TEST, TU in it or their starts, 4 characters or more over 1 s or longer): its length
    /// in units from its first character's end to its last's over the time between them (each
    /// to the decoder's frame; CTC's spread of a word's characters averages out over an over),
    /// replaced as the over grows.
    fn learn_unit(&mut self) {
        let Some(call) = self.runner.as_ref().map(|r| r.call.clone()) else { return };
        let Some((words, t0, t1)) = Self::last_over(&self.copied, self.done_before) else { return };
        if t1 - t0 < 1.0 {
            return;
        }
        // his words, or the start of one (still coming)
        let his = |w: &String| [call.as_str(), "CQ", "TEST", "TU"].iter().any(|x| x.starts_with(w.as_str()));
        if !words.iter().all(his) || words.iter().map(|w| w.len()).sum::<usize>() < 4 {
            return;
        }
        // the over grows: its estimate is replaced
        if t0 == self.unit_over {
            self.units.pop();
        }
        self.unit_over = t0;
        if let Some(u) = crate::keying::over_unit(&words.join(" "), t0, t1) {
            self.units.push(u);
        }
    }

    /// His unit as learned (the median), s.
    fn unit_hint(&self) -> Option<f64> {
        let mut u = self.units.clone();
        if u.is_empty() {
            return None;
        }
        u.sort_by(f64::total_cmp);
        Some(u[u.len() / 2])
    }

    /// The last over heard (characters with no gap of `GAP_OVER_S`) after `after`: its words and
    /// the time of its last character.
    fn last_over(chars: &[Ch], after: f64) -> Option<(Vec<String>, f64, f64)> {
        let v: Vec<&Ch> = chars.iter().filter(|x| x.t > after).collect();
        let last = v.iter().rposition(|x| x.c != ' ')?;
        let mut first = last;
        let mut prev = v[last].t;
        for i in (0..last).rev() {
            if v[i].c == ' ' {
                continue;
            }
            if prev - v[i].t > GAP_OVER_S {
                break;
            }
            first = i;
            prev = v[i].t;
        }
        let text: String = v[first..=last].iter().map(|x| x.c).collect();
        Some((text.split_whitespace().map(String::from).collect(), v[first].t, v[last].t))
    }

    /// The words of the last over (`last_over`), each with the time of its last character.
    fn over_words(chars: &[Ch], after: f64) -> Option<Vec<(String, f64)>> {
        let (_, t_first, _) = Self::last_over(chars, after)?;
        let mut out: Vec<(String, f64)> = vec![];
        let mut cur = String::new();
        let mut t_cur = 0.0;
        for x in chars.iter().filter(|x| x.t >= t_first) {
            if x.c == ' ' {
                if !cur.is_empty() {
                    out.push((std::mem::take(&mut cur), t_cur));
                }
            } else {
                cur.push(x.c);
                t_cur = x.t;
            }
        }
        if !cur.is_empty() {
            out.push((cur, t_cur));
        }
        Some(out)
    }

    /// A word over (`Hunt`) after the last exchange in it (`5NN` and the word after: another's
    /// exchange run into his TU), his call and TEST read with a character wrong taken as such.
    fn his_words(words: &[String], call: &str) -> Vec<String> {
        let from = words.iter().rposition(|w| has_rst(w)).map_or(0, |i| i + 2);
        // one letter off; not its start, which is the word still coming (TES is not TEST yet)
        let near = |w: &str, to: &str| w == to || (w.len() + 1 >= to.len() && !to.starts_with(w) && crate::demo::edit_distance(w, to) <= 1);
        // his call run into the word before it (TUW1XX): two words; its end alone (its start
        // lost, 3 letters or more): his call, whole as it ended
        let split: Vec<String> = words
            .iter()
            .skip(from)
            .flat_map(|w| {
                if call.len() >= 4 && w.len() > call.len() && w.ends_with(call) {
                    vec![w[..w.len() - call.len()].to_string(), call.to_string()]
                } else if call.len() >= 4 && w.len() >= 3 && w.len() < call.len() && call.ends_with(w.as_str()) {
                    vec![call.to_string()]
                } else {
                    vec![w.clone()]
                }
            })
            .collect();
        split
            .iter()
            .map(|w| {
                if call.len() >= 4 && near(w, call) {
                    call.to_string()
                } else if near(w, "TEST") {
                    "TEST".to_string()
                } else {
                    w.clone()
                }
            })
            .collect()
    }

    /// Whether the over invites a call now. His words decide, not silence: others calling is what
    /// a pileup sounds like. It must end in a whole word of his (his call, TEST or TU: not a
    /// partial, not CQ) and hold his call unless it is TU alone. `since`: units since that word in
    /// which he has not gone on; `end_word`: what his overs of this kind have ended with so far.
    fn invites(words: &[String], call: &str, since: f64, end_word: Option<&str>) -> bool {
        if words.is_empty() || words.iter().any(|w| has_rst(w)) {
            return false;
        }
        let pos_call = words.iter().position(|w| w == call);
        let last = words.last().map(String::as_str).unwrap_or("");
        // his call heard (as sent, or misread just before a TEST that ends the over): no CQ
        // invites without it (TEST alone may be the start of `TEST W1XX`); TU alone does, after
        // a QSO
        let n = words.len();
        let misread = |w: &str| crate::demo::is_call(w, "") && 2 * common(w, call) >= call.len();
        let has_call = pos_call.is_some() || (last == "TEST" && n >= 2 && misread(&words[n - 2]));
        if !(last == call || last == "TEST" || last == "TU") || (!has_call && !(n == 1 && last == "TU")) {
            return false;
        }
        if last == "TU" && !has_call {
            // he may go on with his call: at once if he never has, not if he always has
            return match end_word {
                Some(w) => w == "TU",
                None => since >= SLOW_UNITS,
            };
        }
        // a TEST after others' calls begins his next over: his call is still to come
        if last == "TEST" && !(n >= 2 && (words[n - 2] == call || misread(&words[n - 2]))) {
            return since >= SLOW_UNITS;
        }
        // his call is out: the others call now, and so do we. A TEST may follow; where his overs
        // are known to end in one, it is waited for
        last == "TEST" || end_word != Some("TEST") || (n >= 2 && words[n - 2] == "TEST") || since >= TEST_UNITS
    }

    /// Our call in his answer: as sent, run into what came before it, one letter off, 3 of its
    /// letters in a row (part of it lost), or a word about as long that holds all but two of its
    /// letters in a row, 4 at least (JL1NHEE for JL1NIE: a letter's dits misread as two); then
    /// we send it with the exchange, to set it right.
    fn is_mine(w: &str, my: &str) -> bool {
        let run = my.len().saturating_sub(2).max(4);
        let part = w.is_ascii() && my.is_ascii() && w.len() <= my.len() + 2 && (0..(my.len() + 1).saturating_sub(run)).any(|i| w.contains(&my[i..i + run]));
        // another station's call that shares four of ours (JL1NAB) is not ours: a call with a
        // suffix of 3 letters or fewer, more than a letter off
        let suffix = w.len() - w.rfind(|c: char| c.is_ascii_digit()).map_or(0, |i| i + 1);
        let other = suffix <= 3 && crate::demo::is_call(w, my) && !my.contains(w);
        (part && !other)
            // (a whole call three letters off or more is another's, however alike in dots and
            // dashes: JL1MEN and JE3MDU are two of 18 from JL1NIE)
            || (w.len() >= 4 && keyed_alike(w, my) && (suffix > 3 || !crate::demo::is_call(w, my) || crate::demo::edit_distance(w, my) <= 2))
            || w == my || (w.ends_with(my) && w.len() <= my.len() + 2) || (w.len() >= 4 && crate::demo::edit_distance(w, my) <= 1) || (w.len() >= 3 && my.contains(w))
    }

    /// Where our call is in his answer: a word that is ours, or what is left of it right before
    /// his 5NN: no call, ending in our last two letters (`IE 5NN UT`, `JNIE 5NN CA` for JL1NIE).
    fn mine_at(ws: &[String], my: &str) -> Option<usize> {
        let end = my.get(my.len().saturating_sub(2)..).unwrap_or(my);
        ws.iter().position(|w| Self::is_mine(w, my)).or_else(|| {
            ws.windows(2).position(|p| has_rst(&p[1]) && !has_rst(&p[0]) && p[0].ends_with(end) && !crate::demo::is_call(&p[0], my))
        })
    }

    /// His call is known (the spot): what is heard now confirms it is he. A word that holds most
    /// of its letters in their order (3 in 5: `44CC` of NB4CC, `V2USW` of KV2USW), or two of them
    /// right before TEST (only a runner sends it), is his call; so is one run into his TU or TEST
    /// (`NU6UETEST`). The last word while he may still be sending it (`coming`) must reach his
    /// call's last letter. Nothing heard of his call: not confirmed.
    fn confirm(ws: &mut Vec<(String, f64)>, call: &str, coming: bool) {
        let most = (3 * call.len()).div_ceil(5).max(3);
        let is = |w: &str, least: usize| w.is_ascii() && w.len() <= call.len() + 2 && common(w, call) >= least && !["CQ", "TU", "TEST"].contains(&w);
        let mut out: Vec<(String, f64)> = vec![];
        for (w, t) in ws.drain(..) {
            let (mut w, mut tail) = (w, None);
            if w.is_ascii() && w.len() > 5 && w.ends_with("TEST") && is(&w[..w.len() - 4], most) {
                w.truncate(w.len() - 4);
                tail = Some("TEST".to_string());
            }
            if w.is_ascii() && w != call && w.len() > 4 && w.starts_with("TU") && !call.starts_with("TU") && is(&w[2..], most) {
                w = w[2..].to_string();
                out.push(("TU".into(), t));
            }
            out.push((w, t));
            out.extend(tail.map(|x| (x, t)));
        }
        let n = out.len();
        for i in 0..n {
            let before_test = i + 1 < n && out[i + 1].0 == "TEST";
            let w = &out[i].0;
            let whole = i + 1 < n || !coming || w.chars().last() == call.chars().last();
            // (another's whole call before a TEST is a caller, then the runner's next over)
            if whole && is(w, if before_test && !crate::demo::is_call(w, "") { 2 } else { most }) {
                out[i].0 = call.to_string();
            }
        }
        *ws = out;
    }

    /// The word after his TU is his: his call begun (known from the spot: a caller's begins with
    /// another letter), or an exchange, the TU then a caller's (`TU 5NN 100`).
    fn goes_on(w: &str, call: &str) -> bool {
        w.chars().next() == call.chars().next() || w.starts_with(['5', '9']) || (w.len() >= 3 && Self::begins(w, call))
    }

    /// What has been read of the word after `at`, his carrier on or not: the letters he is in the
    /// middle of are not waited for (`read` peeks only while he is off).
    fn next_word(&self, e: &mut Engine, at: f64) -> Result<Option<String>, Error> {
        let mut v: Vec<Ch> = self.copied.iter().filter(|x| x.t > at).cloned().collect();
        if self.when == When::Peek {
            if let Some(ch) = e.channels.first_mut() {
                let end = ch.dec.heard_end_frame();
                for ev in ch.dec.peek()? {
                    let t = ch.frame_time(ev.frame);
                    if let Some(c) = ev.ch.chars().next().filter(|_| ev.frame < end && t > at) {
                        v.push(Ch { t, c });
                    }
                }
            }
        }
        let text: String = v.iter().map(|x| x.c).collect();
        Ok(text.split_whitespace().next().map(String::from))
    }

    /// A word is the start of his call, a letter wrong at most: he is still sending it (W5B of
    /// W5BIZ), not another calling after his over.
    fn begins(w: &str, call: &str) -> bool {
        call.get(..w.len()).is_some_and(|c| crate::demo::edit_distance(w, c) <= 1)
    }

    /// A TU put out at `at` right after his exchange to another (5NN and a state) is that
    /// caller's (`TU 5NN KW`), not the runner's, which follows the caller's exchange.
    fn callers_tu(chars: &[Ch], at: f64) -> bool {
        let before: Vec<Ch> = chars.iter().filter(|x| x.t > at - 12.0 && x.t <= at).cloned().collect();
        let mut words: Vec<(String, f64)> = vec![];
        let mut new = true;
        for x in &before {
            if x.c == ' ' {
                new = true;
            } else if new {
                words.push((x.c.to_string(), x.t));
                new = false;
            } else if let Some(w) = words.last_mut() {
                w.0.push(x.c);
                w.1 = x.t;
            }
        }
        let Some(i) = words.iter().rposition(|w| has_rst(&w.0)) else { return false };
        words.get(i + 1).is_some_and(|w| contest::STATES.contains(&w.0.as_str()) && at - w.1 < CALLERS_TU_S)
            || (i > 0 && crate::demo::is_call(&words[i - 1].0, "") && at - words[i].1 < CALLERS_TU_RST_S)
    }

    /// Ends in a TU run into the word before it (`1KTU`), or is one; no call.
    fn ends_in_tu(w: &str, call: &str) -> bool {
        w == "TU" || (w.ends_with("TU") && w != call && !crate::demo::is_call(w, ""))
    }

    /// Where his words begin after the last exchange in `words`: past the 5NN and the word after
    /// it, but for a TU, his (`599 ATTTU`, `5NN TU`).
    fn after_exchange(words: &[(String, f64)], call: &str) -> usize {
        words.iter().rposition(|x| has_rst(&x.0)).map_or(0, |i| {
            if words.get(i + 1).is_some_and(|x| Self::ends_in_tu(&x.0, call)) { i + 1 } else { i + 2 }
        })
        .min(words.len())
    }

    /// His over after a QSO begins with TU: what is left of the caller's exchange before it is
    /// taken off (`9 1KTU W1XX`: `TU W1XX`), unless his call or TEST is there.
    fn from_his_tu(ws: &mut Vec<(String, f64)>, call: &str) {
        if let Some(i) = ws.iter().rposition(|x| Self::ends_in_tu(&x.0, call))
            && !ws[..i].iter().any(|x| x.0 == call || x.0 == "TEST")
        {
            ws.drain(..i);
            ws[0].0 = "TU".into();
        }
    }

    /// His exchange sent again after our AGN? (`5NN MA`, no other station's call before it):
    /// where its 5NN is.
    fn repeated(words: &[String], my: &str) -> Option<usize> {
        let i = words.iter().position(|w| has_rst(w))?;
        (!words[..i].iter().any(|w| w.len() >= 4 && crate::demo::is_call(w, my))).then_some(i)
    }

    /// A copy is the runner's: the spotted call in it (spaces dropped, one letter off), or an
    /// exchange with a state (`5NN MA`: the JA callers send their power).
    fn is_him(text: &str, call: &str) -> bool {
        let words: Vec<&str> = text.split_whitespace().collect();
        if words.windows(2).any(|w| w[0].ends_with("5NN") && contest::STATES.contains(&w[1])) {
            return true;
        }
        let s: Vec<char> = text.chars().filter(|c| *c != ' ').collect();
        let n = call.chars().count();
        (n.saturating_sub(1)..=n + 1).any(|m| s.windows(m).any(|w| crate::demo::edit_distance(&w.iter().collect::<String>(), call) <= 1))
    }

    /// His overs after a QSO (TU first) end apart from his CQs (`TU W1XX TEST` after `CQ TEST
    /// W1XX`): which one an over is. Noise may stand before the TU (`00 TU W1XX`) or have spoilt it
    /// (`T W1XX`): what begins with neither CQ, TEST nor his call is taken for one.
    fn kind(words: &[String], call: &str) -> usize {
        let cq = words.first().is_none_or(|w| w == "CQ" || w == "TEST" || w == call);
        usize::from(words.iter().any(|w| w == "TU") || (words.len() > 1 && !cq))
    }

    /// Parts of his call heard (2 letters or more, found once in it; a lost ending "W1~" is its
    /// start): its letters are marked heard; once all have been, over this over or earlier ones,
    /// a part of it is read as his call. `coming`: he may be in the middle of the last word (his
    /// carrier not yet off past a word gap): a part that does not reach the end of his call is
    /// then left as it is ("TU KV" of `TU KV2USW`), else we would call over the rest of it.
    fn mend_call(&mut self, words: &[String], call: &str, coming: bool) -> Vec<String> {
        if std::env::var("DISTILLCW_SP_CALL").is_ok_and(|v| v == "0") || call.len() < 4 {
            return words.to_vec();
        }
        if self.call_seen.len() != call.len() {
            self.call_seen = vec![false; call.len()];
        }
        let part = |w: &str| {
            let f = w.trim_end_matches('~');
            (f.len() >= 2 && f.len() < call.len() && !["TEST", "TU", "CQ"].contains(&f) && call.matches(f).count() == 1).then(|| (call.find(f).unwrap(), f.len()))
        };
        for w in words {
            if w == call {
                self.call_seen.iter_mut().for_each(|x| *x = true);
            } else if let Some((i, n)) = part(w) {
                self.call_seen[i..i + n].iter_mut().for_each(|x| *x = true);
            }
        }
        if !self.call_seen.iter().all(|&x| x) {
            return words.to_vec();
        }
        let whole = |i: usize, w: &str| !coming || i + 1 < words.len() || w.ends_with('~') || call.ends_with(w);
        let out: Vec<String> = words.iter().enumerate().map(|(i, w)| if part(w).is_some() && whole(i, w) { call.to_string() } else { w.clone() }).collect();
        if out != words && self.mended_before < self.done_before {
            self.mended_before = self.done_before;
            self.stats.call_mended += 1;
        }
        out
    }

    /// A state we may expect from him: of his call's area, or heard from him before.
    fn expected(&self, state: &str) -> bool {
        self.runner.as_ref().is_some_and(|r| contest::fits_call(&r.call, state)) || self.his_state.as_ref().is_some_and(|h| h.0 == state)
    }

    /// The word `w` stands in the decoder's final copy (not only in the peek) after `after`, and
    /// no more letters of it can come.
    fn is_final(&self, w: &str, after: f64) -> bool {
        let v: Vec<&Ch> = self.copied.iter().filter(|x| x.t > after && x.c != ' ').collect();
        let n = w.chars().count();
        v.windows(n).any(|p| p.iter().map(|x| x.c).eq(w.chars()) && self.confirmed_until >= p[n - 1].t + FINAL_S)
    }

    /// His exchange to another heard in an over: another's call, 5NN, his state (`his_state`).
    fn note_state(&mut self, words: &[String]) {
        let my = self.my.clone();
        let Some(i) = words.iter().position(|w| has_rst(w)) else { return };
        if !words[..i].iter().any(|w| w.len() >= 4 && crate::demo::is_call(w, &my) && !Self::is_mine(w, &my)) {
            return;
        }
        let Some(st) = words.get(i + 1).filter(|w| contest::STATES.contains(&w.as_str()) && *w != "DE") else { return };
        self.his_state = match self.his_state.take() {
            Some((s, n)) if s == *st => Some((s, n + 1)),
            _ => Some((st.clone(), 1)),
        };
    }

    /// The word an inviting over ended with, kept for the next ones: the last of his call, TEST
    /// or TU in it (the calls of others may follow).
    /// Another's exchange run into it is taken off first (`his_words`): what is left is his.
    /// A lost ending makes an over look shorter than it is, never longer: TEST is not unlearnt for
    /// his call, nor his call for TU.
    fn learn(&mut self, words: &[String], call: &str) {
        let words = Self::his_words(words, call);
        if let Some(w) = words.iter().rev().find(|w| *w == call || *w == "TEST" || *w == "TU") {
            let rank = |w: &str| if w == "TU" { 0 } else if w == "TEST" { 2 } else { 1 };
            let end = &mut self.end_word[Self::kind(&words, call)];
            if end.as_ref().is_none_or(|e| rank(w) >= rank(e)) {
                *end = Some(w.clone());
            }
        }
    }

    /// The machine reads the whole passband too (a skimmer beside the single decoder, as in the
    /// contest run), but only from each call of ours until its answer is no longer looked for:
    /// another runner than the one we are on may answer it. It starts on the `SCAN_WARM_S` before
    /// the call, taken in while we send. DISTILLCW_SCAN=0: off; 2: all the time.
    fn scan_band(&mut self, e: &Engine) -> Result<(), Error> {
        let mode = std::env::var("DISTILLCW_SCAN").unwrap_or_default();
        if !matches!(self.when, When::Peek | When::Confirmed) || mode == "0" {
            self.last_rx.clear();
            return Ok(());
        }
        let t = self.t;
        let on = mode == "2" || (matches!(self.ours, Ours::Calling { .. } | Ours::Hunt) && self.sends.last().is_some_and(|x| x.text == self.my && t - x.t1 < ANSWER_S));
        if !on {
            self.scan = None;
            self.scanned.clear();
            let keep = (SCAN_WARM_S * crate::FS as f64) as usize;
            let over = self.last_rx.len().saturating_sub(keep);
            self.last_rx.drain(..over);
            return Ok(());
        }
        let (deaf, my) = (self.deaf(), self.my.clone());
        let waiting = self.last_rx.len() as f64 / crate::FS as f64;
        let sc = self.scan.get_or_insert_with(|| {
            let mut ears = crate::demo::Listener::default();
            ears.extra = contest::STATES;
            Scan { e: Engine::new(e.model(), e.cfg.clone()), ears, t0: t - waiting }
        });
        let n = self.last_rx.len().min((SCAN_STEP_S * crate::FS as f64) as usize);
        let rx: Vec<f32> = self.last_rx.drain(..n).collect();
        sc.e.push(&rx)?;
        sc.e.wf_rows.clear();
        let t0 = sc.t0;
        sc.ears.deaf = deaf.into_iter().map(|(a, b)| (a - t0, b - t0)).collect();
        self.scanned.extend(sc.ears.take(&mut sc.e, &my).words.into_iter().map(|mut k| {
            k.t_first += t0;
            k.t_end += t0;
            k
        }));
        self.scanned.retain(|k| k.t_end > t - 25.0);
        Ok(())
    }

    /// Our call answered off our pitch, by another runner who heard it: his pitch as heard, who
    /// he is (his place on the band map, confirmed by his call where it was heard there) and the
    /// state he sent. The ear hears it as the skimmer does, a moment later.
    fn answered_by_another(&self) -> Option<(f64, String, String, bool)> {
        let t = self.t;
        let own = self.sends.last().filter(|x| x.text == self.my && t > x.t1 && t - x.t1 < ANSWER_S)?;
        let c = self.world.pitch.center;
        // (pitch, words heard there with their ends)
        let mut heard: Vec<(f64, Vec<(String, f64)>)> = vec![];
        if matches!(self.when, When::Peek | When::Confirmed) {
            let mut by: std::collections::BTreeMap<u64, Vec<&crate::demo::Token>> = Default::default();
            for k in &self.scanned {
                by.entry(k.ch.unwrap_or(0)).or_default().push(k);
            }
            for v in by.into_values() {
                heard.push((v[v.len() - 1].f, v.iter().map(|k| (k.text.clone(), k.t_end)).collect()));
            }
        } else {
            let deaf = self.deaf();
            let mut fs: Vec<f64> = self.world.txs.iter().filter(|x| x.who.starts_with("#R") && x.t0 < t && x.t1 > own.t1 && (x.f - c).abs() <= HEARD_HZ).map(|x| x.f).collect();
            fs.sort_by(f64::total_cmp);
            fs.dedup();
            for f in fs {
                let mut words: Vec<(String, f64)> = vec![];
                let mut new = true;
                for (te, ch) in self.world.ear_chars(&self.ear, f, HIS_DF as f64, t - self.pause(), t - 25.0, &deaf) {
                    if ch == ' ' {
                        new = true;
                    } else if std::mem::take(&mut new) {
                        words.push((ch.to_string(), te));
                    } else if let Some(w) = words.last_mut() {
                        w.0.push(ch);
                        w.1 = te;
                    }
                }
                heard.push((f, words));
            }
        }
        for (f, words) in heard.into_iter().filter(|x| (x.0 - c).abs() > OFF_HZ) {
            let Some(i) = words.iter().position(|w| w.1 > own.t1 && w.0.len() >= 4 && Self::is_mine(&w.0, &self.my)) else { continue };
            let Some(j) = words[i + 1..].iter().position(|w| has_rst(&w.0)).map(|j| i + 1 + j) else { continue };
            let Some(st) = words.get(j + 1).filter(|w| contest::STATES.contains(&w.0.as_str())) else { continue };
            // the band map gives 0.1 kHz
            let here = f - c + self.vfo;
            let near: Vec<(&Runner, f64)> = self
                .band
                .iter()
                .filter(|x| !x.ja && x.spotted && !self.log.iter().any(|q| q.call == x.call))
                .map(|x| (x, ((self.fa(x) / 100.0).round() * 100.0 - here).abs()))
                .filter(|x| x.1 <= SPOT_HZ + 15.0)
                .collect();
            let said = |x: &Runner| words.iter().any(|w| common(&w.0, &x.call) >= (3 * x.call.len()).div_ceil(5).max(3) && !Self::is_mine(&w.0, &self.my));
            let him = near.iter().filter(|x| said(x.0)).min_by(|a, b| a.1.total_cmp(&b.1)).or_else(|| near.iter().min_by(|a, b| a.1.total_cmp(&b.1)));
            if let Some((x, _)) = him {
                return Some((f, x.call.clone(), st.0.clone(), words[i].0 == self.my));
            }
        }
        None
    }

    /// The human takes in an answer first.
    fn pause(&self) -> f64 {
        match self.when {
            When::Human => HUMAN_THINK_S,
            When::Oracle => ORACLE_THINK_S,
            _ => 0.0,
        }
    }

    /// The runner at `f` answered our call, not the one we called: zero-beat him, send him our
    /// exchange and log him.
    fn take_other(&mut self, e: &mut Engine, (f, call, st, exact): (f64, String, String, bool)) -> Result<(), Error> {
        let t = self.t;
        let c = self.world.pitch.center;
        self.retune_to(self.vfo + f - c);
        let i = self.band.iter().position(|x| x.call == call).expect("on the band map");
        let run = self.band.remove(i);
        trace(|| format!("{t:7.2} {call} ({:.0} dB) answered us, {:+.0} Hz from the one called: {:?}", run.snr, f - c, run.answering()));
        let ok = run.answering() == Some(Who::Us);
        self.stats.others += 1;
        self.stats.runners += 1;
        if ok {
            self.stats.wins += 1;
        }
        let q = Qso { t, call, ok, f: run.f, answered: None, sent: self.my.clone(), exch_ok: st == run.qth, exch: st, dupe: false };
        if let Some(mut old) = self.runner.replace(run) {
            old.left(t);
            self.band.push(old);
        }
        self.world.retune(None);
        self.come(t);
        e.set_single(c)?;
        let text = if exact { format!("5NN {}", self.power) } else { format!("{} 5NN {}", self.my, self.power) };
        let end = self.send(&text, t + self.react());
        self.log.push(q);
        self.ours = Ours::Logged { end };
        Ok(())
    }

    /// For the trace: who sent over his last answer to us, within 300 Hz of him (Hz off, dB over
    /// him, the share of the answer covered).
    fn over_his_answer(&self) -> String {
        let Some(run) = self.runner.as_ref() else { return String::new() };
        let Some(a) = self.world.txs.iter().rev().find(|x| x.who == run.who() && x.text.contains(&self.my)) else { return String::new() };
        let mut v: Vec<(f64, f64, f64)> = self.world.txs.iter().filter(|x| !x.who.is_empty() && x.who != a.who && x.t0 < a.t1 && x.t1 > a.t0 && (x.f - a.f).abs() < 300.0).map(|x| (x.f - a.f, x.snr - a.snr, (x.t1.min(a.t1) - x.t0.max(a.t0)) / (a.t1 - a.t0))).collect();
        v.sort_by(|x, y| x.0.abs().total_cmp(&y.0.abs()));
        format!("OVER {:.0} dB {}", a.snr, v.iter().map(|x| format!("{:+.0}/{:+.0}/{:.1}", x.0, x.1, x.2)).collect::<Vec<_>>().join(" "))
    }

    /// On a runner from now on: nothing of the last one's is kept.
    fn come(&mut self, t: f64) {
        self.last_rx.clear();
        self.scan = None;
        self.scanned.clear();
        self.human.0 = t;
        self.came = t;
        self.think = None;
        self.copied.clear();
        self.end_word = [None, None];
        self.his_state = None;
        self.noted_before = f64::NEG_INFINITY;
        self.call_seen.clear();
        self.await_exch = None;
        self.done_before = t;
        self.since = t;
        self.losses = 0;
        self.units.clear();
        self.pile.iter_mut().for_each(|x| *x = 0.0);
    }

    /// The operator reads the decoder and acts.
    pub fn listen(&mut self, e: &mut Engine) -> Result<(), Error> {
        let t = self.t;
        if (t * 10.0).round() as i64 % 50 == 0 {
            if let Some(run) = self.runner.as_ref() {
                let since = t - self.since;
                let ch = e.channels.first().map(|c| c.f - run.f);
                let txt: String = self.copied.iter().filter(|c| c.t > t - 10.0).map(|c| c.c).collect();
                trace(|| format!("{t:7.2} VISIT {} {since:.0} s, {} ({:.0} dB) spot {:+.0}, channel {ch:?} Hz off, 10 s: {txt:?}", self.state_name(), run.call, run.snr, self.world.pitch.center - run.f));
            }
        }
        self.scan_band(e)?;
        if matches!(self.ours, Ours::Calling { .. } | Ours::Hunt) {
            if let Some(x) = self.answered_by_another() {
                return self.take_other(e, x);
            }
        }
        let k = match self.ours {
            Ours::Tuning { .. } | Ours::Find => 0,
            Ours::Hunt => 1,
            Ours::Calling { .. } => 2,
            Ours::Logged { .. } => 3,
        };
        self.stats.time_in[k] += t - self.stats.last_listen;
        self.stats.last_listen = t;
        // the machine maps where the others call him, from what our receiver hears around him
        if k != 0 && matches!(self.when, When::Peek | When::Confirmed) && t - self.pile_t >= 0.5 {
            // his own pitch (±10 Hz) only while he has been silent the whole window: what is heard
            // there then is others calling (our own transmission mutes the receiver: nothing then)
            let hint = self.unit_hint();
            let quiet = e.channels.first().and_then(|c| his_keying(c, hint)).is_some_and(|(off, _)| off >= 0.5);
            // only while he is silent: the others call while he listens, and a strong runner's
            // keying spreads tens of Hz either side of him, which would count as callers and
            // move our call away every time (DISTILLCW_SP_PILE_TX=1: counted while he sends too)
            let listen_only = std::env::var("DISTILLCW_SP_PILE_TX").map_or(true, |v| v != "1");
            if let Some(f) = e.channels.first().map(|c| c.f).filter(|_| quiet || !listen_only) {
                self.pile_t = t;
                let x = e.recent_audio(crate::FS / 2);
                if x.len() == crate::FS / 2 {
                    // who is there, not how loud at our end (his ear hears each at its own
                    // strength): a peak 10 dB over the window's floor counts once
                    let sp = pile_spectrum(&x, f);
                    let mut v = sp.clone();
                    v.sort_by(f64::total_cmp);
                    // a carrier: 20 dB over the window's median (noise and static crashes stay
                    // under it in 2 Hz) and the highest within 15 Hz (not a keying sideband)
                    let floor = v[v.len() / 2];
                    for i in 0..sp.len() {
                        let near = &sp[i.saturating_sub(3)..(i + 4).min(sp.len())];
                        let his = ((i as f64 - PILE_N as f64) * PILE_BIN).abs() <= 10.0;
                        if sp[i] > floor * 100.0 && near.iter().all(|&x| x <= sp[i]) && (quiet || !his) {
                            self.pile[i] += 1.0;
                        }
                    }
                }
            }
        }
        match self.ours {
            Ours::Tuning { until } => {
                if t >= until {
                    // on him: he has been running all along, and we land wherever in his CQs and
                    // QSOs we land (what he sent before is not heard by the decoder)
                    let Some((_, to, _, _, call)) = self.tuning.take() else {
                        self.next_runner(t);
                        return Ok(());
                    };
                    self.retune_to(to);
                    let Some(i) = self.band.iter().position(|r| r.call == call) else {
                        self.next_runner(t);
                        return Ok(());
                    };
                    let mut run = self.band.remove(i);
                    trace(|| format!("{t:7.2} arrive {} ({})", run.call, match run.phase { Phase::Invite { at, .. } => format!("next over at {at:.2}"), Phase::Listen { te, .. } => format!("listening since {te:.2}"), Phase::Answered { .. } => "answering".into() }));
                    // our calls to the last runner are not to him
                    run.seen_ours = t;
                    // tuned to the spot (or zero-beaten): the IF filter on our pitch
                    self.world.retune(None);
                    self.runner = Some(run);
                    // the oracle too calls only on overs ending after we came
                    self.stats.runners += 1;
                    self.come(t);
                    if self.alone && matches!(self.when, When::Peek | When::Confirmed) {
                        // no one to zero-beat him: the machine knows his call and the spot, not
                        // his pitch; it decodes every station near our pitch until one is he,
                        // then zero-beats him
                        e.set_skimmer();
                        let ids: Vec<u64> = e.channels.iter().map(|c| c.id).collect();
                        for id in ids {
                            e.close(id);
                        }
                        self.heard.clear();
                        self.ours = Ours::Find;
                    } else {
                        // zero-beaten (the operator's ear): he is on our pitch; the human and the
                        // oracle hear him anywhere in the passband anyway
                        e.set_single(self.world.pitch.center)?;
                        self.ours = Ours::Hunt;
                    }
                }
                return Ok(());
            }
            Ours::Find => {
                if t - self.since > FIND_S {
                    self.stats.not_found += 1;
                    trace(|| format!("{t:7.2} his carrier not found"));
                    return self.move_on(t);
                }
                // every station within FIND_HZ decoded (the skimmer): he is the one whose copy
                // holds the spotted call, or a W's exchange (`is_him`)
                let c = self.world.pitch.center;
                let call = self.runner.as_ref().unwrap().call.clone();
                let mut his = None;
                for ch in e.channels.iter_mut().filter(|ch| (ch.f - c).abs() <= FIND_HZ) {
                    let evs = std::mem::take(ch.dec.events.get_or_insert_with(Vec::new));
                    let v = self.heard.entry(ch.id).or_default();
                    for ev in evs {
                        if let Some(x) = ev.ch.chars().next() {
                            v.push(Ch { t: ch.frame_time(ev.frame), c: x });
                        }
                    }
                    let text: String = v.iter().map(|x| x.c).collect();
                    if his.is_none() && Self::is_him(&text, &call) {
                        his = Some((ch.id, ch.f));
                    }
                }
                if ((t * 10.0).round() as i64) % 20 == 0 {
                    let truth = self.runner.as_ref().unwrap().f;
                    let v: Vec<String> = e.channels.iter().map(|ch| format!("{:.0}:{:?}", ch.f, self.heard.get(&ch.id).map(|v| v.iter().map(|x| x.c).collect::<String>()).unwrap_or_default())).collect();
                    trace(|| format!("{t:7.2} finding (he is at {truth:.0}): {}", v.join(" ")));
                }
                if let Some((id, f)) = his {
                    let truth = self.runner.as_ref().unwrap().f;
                    trace(|| format!("{t:7.2} {call} found at {f:.1} Hz (he is at {truth:.1})"));
                    if (f - truth).abs() > 15.0 {
                        self.stats.wrong_lock += 1;
                    }
                    self.stats.find_s.push(t - self.since);
                    // that channel on, its copy so far ours
                    self.copied = self.heard.remove(&id).unwrap_or_default();
                    self.heard.clear();
                    e.single_on(id);
                    // and zero-beat him (the rig retuned by CAT): the IF filter centred on him,
                    // else the callers on his far side sit on its skirt, missing from our map
                    self.world.retune(Some(f));
                    self.ours = Ours::Hunt;
                }
                return Ok(());
            }
            Ours::Hunt => {
                let call = self.runner.as_ref().unwrap().call.clone();
                if t - self.since > STAY_S || self.losses >= LOSSES {
                    return self.move_on(t);
                }
                if self.when != When::Oracle && t - self.since > NOTHING_S && self.copied.iter().filter(|x| x.c != ' ' && x.t > t - NOTHING_S).count() < 3 {
                    trace(|| format!("{t:7.2} nothing copied of {call} for {NOTHING_S:.0} s"));
                    self.stats.silent += 1;
                    return self.move_on(t);
                }
                let go = match self.when {
                    When::Oracle => {
                        let run = self.runner.as_ref().unwrap();
                        match run.listening_since() {
                            Some(te) if te > self.human.0 => {
                                if self.human.1 < 0.0 {
                                    self.human.1 = self.r.uniform(REACT.0, REACT.1);
                                }
                                if t >= te + self.human.1 {
                                    self.human = (te, -1.0);
                                    true
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        }
                    }
                    _ => {
                        let chars = self.read(e, self.when == When::Peek)?;
                        let hint = self.unit_hint();
                        let kq = self.his_carrier(e);
                        let kq = kq.map(|(off, unit)| (off, if hint.is_some() { unit } else { unit.max(UNLEARNT_UNIT_S) }));
                        let off = kq.map_or(0.0, |(off, unit)| off / unit);
                        // past 1 s of his silence he is about to answer: too late, wait for the
                        // next one
                        let late = kq.is_some_and(|(off, _)| off > LATE_S);
                        // he answered another: the over before it invited, and ended so
                        if let Some((words, t_first, t_last)) = Self::last_over(&chars, self.done_before) {
                            if words.iter().any(|w| has_rst(w)) && !words.iter().any(|w| w == "TU") {
                                if t - t_last > 1.0 && self.noted_before < t_first {
                                    self.noted_before = t_first;
                                    self.note_state(&words);
                                }
                                if let Some((prev, _, _)) = Self::last_over(&chars.iter().filter(|x| x.t < t_first).cloned().collect::<Vec<_>>(), self.done_before - 30.0) {
                                    self.learn(&prev, &call);
                                }
                                let _ = t_last;
                            }
                        }
                        // his words (after any exchange, misread ones mended), then the calls of
                        // others after his over taken off: his over ends before them
                        let all = Self::over_words(&chars, self.done_before).unwrap_or_default();
                        // he may be in the middle of the last word: a carrier read as off for
                        // longer than since the last character copied has missed his elements
                        let coming = match (kq, all.last()) {
                            (Some((_, unit)), Some(x)) => off.min((t - x.1) / unit + 2.0) < SLOW_UNITS,
                            _ => off < SLOW_UNITS,
                        };
                        let mended = self.mend_call(&all.iter().map(|x| x.0.clone()).collect::<Vec<_>>(), &call, coming);
                        let all: Vec<(String, f64)> = mended.into_iter().zip(all.iter().map(|x| x.1)).collect();
                        // another was answered: his exchange comes first (its TU is not the
                        // runner's); once heard (a word with 5NN and the one after it, all after
                        // what we have dealt with) the runner's TU follows it
                        if let Some(t0) = self.await_exch {
                            if let Some(i) = all.iter().rposition(|x| has_rst(&x.0)).filter(|&i| i + 1 < all.len()) {
                                // (a TU there is the runner's: kept)
                                self.done_before = if Self::ends_in_tu(&all[i + 1].0, &call) { all[i].1 } else { all[i + 1].1 };
                                self.await_exch = None;
                            } else if t - t0 >= 8.0 {
                                self.await_exch = None;
                            }
                        }
                        // each of his words with the time of the copied word it came from (a word
                        // split in two gives both its time)
                        let from = Self::after_exchange(&all, &call);
                        let mut ws: Vec<(String, f64)> = all[from..]
                            .iter()
                            .flat_map(|(w, tw)| Self::his_words(std::slice::from_ref(w), &call).into_iter().map(move |x| (x, *tw)))
                            .collect();
                        Self::from_his_tu(&mut ws, &call);
                        Self::confirm(&mut ws, &call, coming);
                        let my = self.my.clone();
                        let n = ws.len();
                        while ws.last().is_some_and(|(w, _)| w != &call && w != "TEST" && w != "TU" && crate::demo::is_call(w, &my) && !Self::begins(w, &call)) {
                            ws.pop();
                        }
                        // after a TU, what is neither the start of his call nor of an exchange is
                        // others calling, read in pieces
                        let others = ws.len() == 2 && ws[0].0 == "TU" && !Self::goes_on(&ws[1].0, &call);
                        if others {
                            ws.pop();
                        }
                        let t_his = ws.last().map_or(f64::NEG_INFINITY, |x| x.1);
                        let unit = kq.map_or_else(|| hint.unwrap_or(UNLEARNT_UNIT_S), |k| k.1);
                        let after = (t - t_his) / unit;
                        // time since his last word, whoever else is sending: they call him, and
                        // so do we. Only while it may be he who sends on, till a letter of it
                        // would have been read, is it no time at all (a weak carrier's elements
                        // missed make his silence look long: no longer than since that word)
                        let since = if ws.len() < n && !ws.is_empty() && !others {
                            f64::INFINITY
                        } else if off.min(after + 2.0) >= SLOW_UNITS {
                            after.max(SLOW_UNITS)
                        } else if after >= LETTER_UNITS && !self.next_word(e, t_his)?.is_some_and(|w| Self::goes_on(&w, &call)) {
                            after
                        } else {
                            0.0
                        };
                        self.why = format!("{:?} off {off:.1} units, since {since:.0}, his last word {:.1} s ago, late {late}, await {:?}, end word {:?}", ws.iter().map(|x| &x.0).collect::<Vec<_>>(), t - t_his, self.await_exch, self.end_word);
                        let words: Vec<String> = ws.into_iter().map(|x| x.0).collect();
                        match Self::last_over(&chars, self.done_before).map(|o| (words, o.1, o.2)) {
                            Some((words, _, t_last)) if !words.is_empty() && t - t_his < LATE_WORD_S && !late => {
                                let his = words.iter().any(|w| w == &call || w == "TEST");
                                let _ = t_last;
                                match self.await_exch {
                                    Some(t0) if !his && !(words == ["TU"] && t_his - t0 > AWAIT_TU_S) => false,
                                    _ if words == ["TU"] && Self::callers_tu(&chars, t_his) => false,
                                    _ => {
                                        let kind = Self::kind(&words, &call);
                                        let end_word = self.end_word[kind].clone();
                                        // a CQ has a TEST in it: his call alone does not end one
                                        let known = end_word.clone().filter(|w| kind == 1 || *w != call);
                                        let go = Self::invites(&words, &call, since, known.as_deref());
                                        if go {
                                            // expected: he was ready as the word came
                                            let ready = Self::invites(&words, &call, 0.0, known.as_deref());
                                            self.ended = if ready { t_his } else { t };
                                            self.await_exch = None;
                                            // (its end is only what we took for one: TEST is sure;
                                            // the rest is learnt from overs known to have ended)
                                            if words.last().is_some_and(|w| w == "TEST") {
                                                self.learn(&words, &call);
                                            }
                                        }
                                        go
                                    }
                                }
                            }
                            _ => false,
                        }
                    }
                };
                let why_now = self.why.clone();
                if go {
                    self.whys.clear();
                }
                if let Some(te) = self.chance {
                    if t >= te - 0.2 {
                        self.whys.push(format!("{t:.1}: {}", self.why));
                    }
                    self.why.clear();
                    if go {
                        self.chance = None;
                    } else if t >= te + 1.0 {
                        let run = self.runner.as_ref().unwrap();
                        let w = std::mem::take(&mut self.whys);
                        trace(|| format!("missed ({} {:.0} dB {:.0} wpm, over ended {te:.2}):\n    {}", run.call, run.snr, run.kp.wpm, w.join("\n    ")));
                        self.chance = None;
                    }
                }
                if go && self.log.iter().any(|q| q.call == call) {
                    // tuning: his call heard, and he is in our log: a dupe, on to the next
                    self.stats.dupes_passed += 1;
                    trace(|| format!("{t:7.2} {call} is in the log: passed by"));
                    return self.move_on(t);
                }
                if go {
                    if let Some((w, _, _)) = Self::last_over(&self.copied, self.done_before) {
                        let run = self.runner.as_ref().unwrap();
                        trace(|| format!("{t:7.2} go on {w:?} (runner listening: {:?}, end word {:?}) on {}", run.listening_since(), self.end_word, why_now));
                    }
                    if std::env::var_os("DISTILLCW_SP_FINE").is_some() {
                        if let Some(ch) = e.channels.first() {
                            let v: Vec<String> = ch.fine.iter().rev().take(300).collect::<Vec<_>>().into_iter().rev().map(|x| format!("{:.0}/{:.0}", 10.0 * (x.1 + 1e-12).log10(), x.2)).collect();
                            eprintln!("  keying {:?}\n  fine {}", his_keying(ch, self.unit_hint()), v.join(" "));
                        }
                    }
                    let t0 = match self.when {
                        When::Oracle => t,
                        When::Human => t.max(self.ended + self.r.uniform(REACT.0, REACT.1)),
                        _ => t + OUR_REACT_S,
                    };
                    if self.when == When::Human {
                        // the human calls away from the callers he has heard with this runner (two
                        // characters or more copied, our receiver not muted), each placed by ear
                        // within ±20 Hz
                        let run = self.runner.as_ref().unwrap();
                        let (rf, who, came, deaf) = (run.f, run.who(), self.came, self.deaf());
                        let mut heard = vec![];
                        let at: Vec<f64> = self.world.txs.iter().filter(|x| !x.who.is_empty() && x.who != who && (x.f - rf).abs() <= PILE_HZ && x.t1 > came && x.t0 < t).map(|x| x.f).collect();
                        for f in at {
                            if self.world.ear_chars(&self.ear, f, 1e-6, t, came, &deaf).iter().filter(|c| c.1 != ' ' && c.1 != '~').count() >= 2 {
                                heard.push(f - rf + self.r.uniform(-JITTER_HZ, JITTER_HZ));
                            }
                        }
                        let df = our_df(&heard);
                        trace(|| format!("{t:7.2} we call {df:+.0} Hz from him (heard {heard:.0?})"));
                        self.runner.as_mut().unwrap().next_df = Some(df);
                    }
                    // the machine places its call from what it heard itself: on his pitch when its
                    // map is empty (never from where the others really called)
                    if matches!(self.when, When::Peek | When::Confirmed) && std::env::var("DISTILLCW_SP_PILE").map_or(true, |v| v != "0") {
                        let df = pile_df(&self.pile);
                        let marks: Vec<String> = self.pile.iter().enumerate().filter(|x| *x.1 > 0.0).map(|(i, &p)| format!("{:+.0}:{p:.0}", (i as f64 - PILE_N as f64) * PILE_BIN)).collect();
                        let rf = self.runner.as_ref().unwrap().f;
                        let truth: Vec<String> = self.world.txs.iter().filter(|x| x.t1 > t - 20.0 && x.t0 < t && !x.who.is_empty()).map(|x| format!("{}{:+.0}", if x.who.starts_with("#C") { "c" } else { "?" }, x.f - rf)).collect();
                        trace(|| format!("{t:7.2} we call {df:+.0} Hz from him (map {}) (on air {})", marks.join(" "), truth.join(" ")));
                        self.runner.as_mut().unwrap().next_df = Some(df);
                    }
                    let my = self.my.clone();
                    let end = self.send(&my, t0);
                    let run = self.runner.as_ref().unwrap();
                    self.stats.calls += 1;
                    self.stats.delays.push(t0 - run.te);
                    // his phase is already listening while his over goes out (`te` its end)
                    if run.listening_since().is_none_or(|te| heard_part(t0, end, te) < HEARD_PART) {
                        self.stats.off_turn += 1;
                    }
                    self.ours = Ours::Calling { end, agn: false };
                }
            }
            Ours::Calling { end, agn } => {
                // his answer: read as we call (`Human` as `Peek`: a human answers 0.3 s or so after
                // the over); it has ended once his carrier has been off past a word gap, and
                // without the peek once the copy is final up to then
                let peek = self.when != When::Confirmed;
                let chars = self.read(e, peek)?;
                let after = end + crate::demo::break_in_s();
                if t < after {
                    return Ok(());
                }
                let call = self.runner.as_ref().unwrap().call.clone();
                let copied: Vec<Ch> = chars.into_iter().filter(|x| x.t > after).collect();
                // the perfect decoder: from the truth
                let by_ear = self.when == When::Oracle;
                let think = ORACLE_THINK_S;
                let over = if by_ear {
                    // by ear: his next transmission, once over, and the time to take it in
                    let who = self.runner.as_ref().unwrap().who();
                    match self.world.heard_by(&self.ear, &who, t, after) {
                        Some((ws, t1, _)) if t >= t1 + think => {
                            Some((ws.into_iter().map(|x| x.0.unwrap_or_else(|| "?".into())).collect::<Vec<_>>(), after, t1))
                        }
                        _ => None,
                    }
                } else {
                    // his carrier off past a word gap, no longer than since the last character
                    // copied (a unit or two after its end), and no character for `GAP_OVER_S`
                    // (CTC puts a word's characters out up to 0.8 s apart): more of his answer
                    // may still come before that
                    // What we need decides: our call and a state after it (his answer whole: the
                    // state is its last word) and his carrier off past a character's gap: we
                    // send. Anything less waits for his over to have surely ended, on the
                    // decoder's final copy (no peek), before we act on it (AGN?, or it was not us).
                    let off = self.his_carrier(e);
                    let my = self.my.clone();
                    // whole too: another's call and 5NN after it (he answered another; ours lost
                    // before 5NN is not that: no call there)
                    // (a state that fits neither his call nor what we heard him send may be cut
                    // short, NC of NY: that waits for the final copy)
                    let whole = |ws: &[String]| {
                        Self::mine_at(ws, &my).is_some_and(|i| ws[i + 1..].iter().find(|w| contest::STATES.contains(&w.as_str())).is_some_and(|w| self.expected(w) || self.is_final(w, after)))
                            || ws.windows(2).any(|p| has_rst(&p[1]) && p[0].len() >= 4 && crate::demo::is_call(&p[0], &my) && !Self::is_mine(&p[0], &my))
                    };
                    Self::last_over(&copied, after).filter(|o| {
                        off.is_some_and(|(off, unit)| {
                            let off = off.min(t - o.2 + 2.0 * unit);
                            if whole(&o.0) {
                                off >= FAST_UNITS * unit
                            } else {
                                off >= SLOW_UNITS * unit && t - o.2 >= GAP_OVER_S && self.confirmed_until >= t - off
                            }
                        })
                    })
                };
                // the human takes it in, then acts on it
                let over = if self.when == When::Human {
                    if let (None, Some(o)) = (&self.think, over) {
                        let end = t - self.his_carrier(e).map_or(0.0, |k| k.0);
                        self.think = Some((end + HUMAN_THINK_S, o));
                    }
                    match &self.think {
                        Some((at, _)) if t < *at => return Ok(()),
                        Some(_) => self.think.take().map(|x| x.1),
                        None => None,
                    }
                } else {
                    over
                };
                // nothing of his heard yet
                let nothing = if by_ear {
                    let who = self.runner.as_ref().unwrap().who();
                    self.world.heard_by(&self.ear, &who, t, after).is_none()
                } else {
                    copied.iter().all(|x| x.c == ' ')
                };
                trace(|| format!("{t:7.2} calling: confirmed to {:.2}, copied after {after:.2}: {:?}", self.confirmed_until, copied.iter().map(|x| format!("{}@{:.2}", x.c, x.t)).collect::<Vec<_>>().join(" ")));
                if let Some(o) = &over {
                    trace(|| format!("{t:7.2} we read his answer: {:?}", o.0));
                }
                let my = self.my.clone();
                let Some((words, _, t_last)) = over else {
                    // nothing of his heard 4 s after our call and 3 s after the band last had a
                    // signal on it (he answers once every caller has ended), or no end in 12
                    let quiet = e.channels.first().map_or(f64::NEG_INFINITY, last_signal);
                    // (not while he sends what looks like our call: he answers late when callers run on)
                    let ours = |ws: &[String]| Self::mine_at(ws, &my).is_some() || ws.last().is_some_and(|w| w.len() >= 2 && my.starts_with(w.as_str()));
                    let sending = t < after + ANSWER_MAX_S
                        && self.his_carrier(e).is_some_and(|(off, _)| off < 1.0)
                        && Self::last_over(&copied, after).is_some_and(|o| ours(&o.0));
                    if (nothing && t > after + 4.0 && t > quiet + 3.0) || (t > after + 12.0 && !sending) {
                        self.lost(t);
                    }
                    return Ok(());
                };
                // our call: as sent, run into what came before it, or one letter off (then we
                // send it with the exchange, to set it right)
                let mine = Self::mine_at(&words, &my);
                // after our AGN? he sends his exchange alone, without our call
                let again = if agn && mine.is_none() { Self::repeated(&words, &my) } else { None };
                if let Some(i) = mine.or(again) {
                    let exact = again.is_some() || words[i] == my;
                    let state = words[i + 1..].iter().find(|w| contest::STATES.contains(&w.as_str())).cloned();
                    // his state as heard before we called: taken when the answer lacks it, and
                    // over the one copied when heard so twice or more
                    let heard = self.his_state.clone().filter(|_| std::env::var("DISTILLCW_SP_STATE").map_or(true, |v| v != "0"));
                    let state = match (state, heard) {
                        (None, Some((h, _))) => {
                            self.stats.state_heard += 1;
                            Some(h)
                        }
                        (Some(s), Some((h, n))) if s != h && n >= 2 => {
                            self.stats.state_heard += 1;
                            Some(h)
                        }
                        (s, _) => s,
                    };
                    match state {
                        Some(st) => {
                            let run = self.runner.as_ref().unwrap();
                            let ok = run.answering() == Some(Who::Us);
                            let q = Qso {
                                t,
                                call: run.call.clone(),
                                ok,
                                f: run.f,
                                answered: None,
                                sent: self.my.clone(),
                                exch_ok: st == run.qth,
                                exch: st,
                                dupe: false,
                            };
                            let text = if exact { format!("5NN {}", self.power) } else { format!("{my} 5NN {}", self.power) };
                            let end = self.send(&text, t + self.react());
                            self.log.push(q);
                            self.ours = Ours::Logged { end };
                        }
                        None if !agn => {
                            self.stats.agn += 1;
                            let end = self.send("AGN?", t + self.react());
                            self.ours = Ours::Calling { end, agn: true };
                        }
                        None => {
                            self.stats.no_state += 1;
                            self.lost(t)
                        }
                    }
                    if self.runner.as_ref().unwrap().answering() == Some(Who::Us) && !agn {
                        self.stats.wins += 1;
                    }
                } else if words.iter().any(|w| has_rst(w)) {
                    // another was answered: his exchange, then the runner's TU
                    self.note_state(&words);
                    self.done_before = t_last;
                    self.await_exch = Some(t);
                    self.lost_keep(t);
                } else if Self::invites(&words, &call, f64::INFINITY, None) {
                    // he called again (he did not hear us)
                    self.learn(&words, &call);
                    self.done_before = after;
                    self.lost_keep(t);
                } else if t > after + 12.0 {
                    self.lost(t);
                }
            }
            Ours::Logged { end } => {
                // we tune away once his TU (his next over) has ended, as heard (by ear, or the
                // decoder's copy with his carrier off past a word gap), or after 4 s with nothing
                // of his heard, 10 s in all
                let peek = self.when != When::Confirmed;
                let chars = self.read(e, peek)?;
                let after = end + crate::demo::break_in_s();
                if t < after {
                    return Ok(());
                }
                let (heard, nothing) = if self.when == When::Oracle {
                    let who = self.runner.as_ref().unwrap().who();
                    match self.world.heard_by(&self.ear, &who, t, after) {
                        Some((_, t1, _)) => (t >= t1 + ORACLE_THINK_S, false),
                        None => (false, true),
                    }
                } else {
                    let copied: Vec<Ch> = chars.into_iter().filter(|x| x.t > after).collect();
                    let off = self.his_carrier(e);
                    let ended = off.is_some_and(|(off, unit)| off >= SLOW_UNITS * unit && (peek || self.confirmed_until >= t - off));
                    (ended && Self::last_over(&copied, after).is_some(), copied.iter().all(|x| x.c == ' '))
                };
                let heard = if self.when == When::Human {
                    if heard && self.think.is_none() {
                        self.think = Some((t + HUMAN_THINK_S - SLOW_UNITS * self.unit_hint().unwrap_or(UNLEARNT_UNIT_S), (vec![], t, t)));
                    }
                    self.think.as_ref().is_some_and(|x| t >= x.0)
                } else {
                    heard
                };
                if heard {
                    trace(|| format!("{t:7.2} heard his TU: moving on"));
                }
                if heard || (nothing && t > after + 4.0) || t > after + 10.0 {
                    trace(|| format!("{t:7.2} logged: {}", self.over_his_answer()));
                    let q = self.log.last().unwrap();
                    if !q.ok {
                        self.stats.busts += 1;
                    } else if !q.exch_ok {
                        self.stats.exch_wrong += 1;
                    } else {
                        self.stats.qsos += 1;
                    }
                    return self.move_on(t);
                }
            }
        }
        Ok(())
    }

    fn lost(&mut self, t: f64) {
        self.done_before = t;
        self.lost_keep(t);
    }

    fn lost_keep(&mut self, t: f64) {
        // given up while he was answering us: our call not read in his answer (`no_state`
        // counts the answers read without a state among these)
        if matches!(self.ours, Ours::Calling { .. }) && self.runner.as_ref().is_some_and(|r| r.answering() == Some(Who::Us)) {
            self.stats.missed_answer += 1;
            trace(|| format!("{t:7.2} lost although he answered us: {}", self.over_his_answer()));
        }
        self.think = None;
        self.losses += 1;
        self.human.1 = self.r.uniform(REACT.0, REACT.1);
        self.ours = Ours::Hunt;
    }

    fn move_on(&mut self, t: f64) -> Result<(), Error> {
        if let Some(mut run) = self.runner.take() {
            run.left(t);
            self.passed.retain(|p| p.0 != run.call && t - p.1 < PASS_S);
            self.passed.push((run.call.clone(), t));
            self.band.push(run);
        }
        // nobody else hears us once we have moved
        for run in self.band.iter_mut().filter(|x| x.seen_ours.is_finite()) {
            run.left(t);
        }
        self.human = (f64::NEG_INFINITY, self.r.uniform(REACT.0, REACT.1));
        self.think = None;
        self.units.clear();
        self.pile.iter_mut().for_each(|x| *x = 0.0);
        self.next_runner(t);
        Ok(())
    }

    /// What we are doing, for a window: tuning, hunting (waiting for his CQ to end), calling (our
    /// call out, waiting for his answer), logged.
    pub fn state_name(&self) -> &'static str {
        match self.ours {
            Ours::Tuning { .. } => "tuning",
            Ours::Find => "finding",
            Ours::Hunt => "hunt",
            Ours::Calling { .. } => "calling",
            Ours::Logged { .. } => "logged",
        }
    }

    /// The other JA stations waiting for the runner.
    pub fn rivals(&self) -> usize {
        self.runner.as_ref().map_or(0, |r| r.rivals.len())
    }

    /// Our speed, wpm.
    pub fn wpm(&self) -> f64 {
        self.kp.wpm
    }

    /// QSOs an hour so far.
    pub fn rate(&self) -> f64 {
        self.stats.qsos as f64 * 3600.0 / self.t.max(1.0)
    }
}

/// The same dots and dashes but for one in eight, wherever the letters were cut (`JL16E` is
/// JL1NIE with a dot too many: N I E and 6 differ in their gaps only).
fn keyed_alike(a: &str, b: &str) -> bool {
    let code = |w: &str| w.chars().map(crate::demo::code).collect::<Option<String>>();
    match (code(a), code(b)) {
        (Some(x), Some(y)) => crate::demo::edit_distance(&x, &y) <= y.len() / 8,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn our_call_misread_is_ours() {
        // heard in the demo (2026-12-23): I E read as H E E; taken for another station's call
        for w in ["JL1NIE", "JL1NHEE", "JL1NHE", "JL1N", "NIE", "TUJL1NIE", "JL1NIS", "JL16E", "JL1NH", "JP2NIE"] {
            assert!(Sp::is_mine(w, "JL1NIE"), "{w}");
        }
        for w in ["JL1ABC", "JA1NHE", "JH7XYZ", "5NN", "TEST", "K1NHEE", "JL1MEN", "JE3MDU"] {
            assert!(!Sp::is_mine(w, "JL1NIE"), "{w}");
        }
        assert!(!Sp::is_mine("W1AB", "K1AW") && Sp::is_mine("W1AW", "W1AW"));
    }

    #[test]
    fn rivals_calling_at_once_stay_in_range() {
        for (lo, hi) in [(0, 0), (2, 2), (3, 6), (0, 1)] {
            let mut r = Rng::new(7);
            let mut w = World::with_contest(7, "JL1NIE", 0.0, 0, 0, vec![], Pitch::single(), Some(Contest::default()));
            let mut seen = std::collections::HashSet::new();
            for k in 0..60 {
                let mut run = Runner::new(&mut r, &w.pitch, 0.0, 0.0, Some((lo, hi)));
                for j in 0..4 {
                    run.enter_listen(&mut w, &mut r, (10 * (4 * k + j)) as f64, 0.0);
                    seen.insert(run.calls.len());
                }
            }
            assert!(seen.iter().all(|n| (lo..=hi).contains(n)), "{lo}-{hi}: {seen:?}");
            assert_eq!(seen.len(), hi - lo + 1, "{lo}-{hi}: {seen:?}");
        }
    }

    #[test]
    fn runners_nearby_are_runners_and_the_strongest_is_called() {
        let mut sp = Sp::new(5, "JL1NIE", 28.0, When::Peek);
        sp.nearby = (2, 2);
        sp.make_band();
        assert!(sp.band.iter().filter(|x| x.ja).count() >= JA_RUNNERS);
        let (_, to, _, _, call) = sp.tuning.clone().unwrap();
        let near: Vec<&Runner> = sp.band.iter().filter(|x| (sp.fa(x) - to).abs() <= 2.0 * NEAR_HZ.1 + 20.0).collect();
        assert!(near.len() >= 3, "{}", near.len());
        let at: Vec<f64> = sp.band.iter().map(|x| sp.fa(x)).collect();
        assert!(at.iter().enumerate().all(|(i, a)| at[..i].iter().all(|b| (a - b).abs() >= NEAR_SEP_HZ - 1e-6)));
        let him = sp.band.iter().find(|x| x.call == call).unwrap();
        assert!(!him.ja);
        assert!(near.iter().filter(|x| !x.ja && x.spotted && (sp.fa(x) - to).abs() < HEARD_HZ - NEAR_HZ.1 / 2.0).all(|x| x.snr <= him.snr));
    }

    #[test]
    fn what_is_left_of_our_call_before_his_5nn_is_ours() {
        let w = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        for (x, i) in [("IE 5NN UT", 0), ("JNIE 5NN CA", 0), ("JL1T IE 5NN ID", 1), ("JL16E 5NN BC", 0)] {
            assert_eq!(Sp::mine_at(&w(x), "JL1NIE"), Some(i), "{x}");
        }
        for x in ["5NN RI", "JA1QIE 5NN CA", "KR 5NN OH", "IE TEST", "TU KI2U TEST"] {
            assert_eq!(Sp::mine_at(&w(x), "JL1NIE"), None, "{x}");
        }
    }

    #[test]
    fn a_state_cut_short_waits_for_the_final_copy() {
        let mut sp = Sp::new(1, "JL1NIE", 28.0, When::Peek);
        let ch = |x: &str| x.chars().enumerate().map(|(i, c)| Ch { t: 10.0 + 0.2 * i as f64, c }).collect::<Vec<_>>();
        // NC in the peek only: the final copy has gone as far as the N
        sp.copied = ch("5NN N");
        sp.confirmed_until = 11.0;
        assert!(!sp.is_final("NC", 9.0));
        // the whole of it, but more of the letter may come yet; then it is final
        sp.copied = ch("5NN NY");
        assert!(!sp.is_final("NY", 9.0));
        sp.confirmed_until = 11.5;
        assert!(sp.is_final("NY", 9.0) && !sp.is_final("NC", 9.0));
        // copied before our call: not his answer
        assert!(!sp.is_final("NY", 12.0));
    }

    #[test]
    fn a_lost_ending_does_not_make_his_overs_shorter() {
        let w = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        let call = "KD6GFU";
        // noise before the TU, or the TU spoilt: still an over after a QSO, not a CQ
        for (x, k) in [("TU KD6GFU TEST", 1), ("00 TU KD6GFU", 1), ("T KD6GFU", 1), ("CQ TEST KD6GFU", 0), ("KD6GFU TEST", 0), ("KD6GFU", 0)] {
            assert_eq!(Sp::kind(&w(x), call), k, "{x}");
        }
        let mut sp = Sp::new(1, "JL1NIE", 28.0, When::Peek);
        sp.learn(&w("TU KD6GFU TEST"), call);
        sp.learn(&w("TU KD6GFU"), call);
        sp.learn(&w("TU"), call);
        assert_eq!(sp.end_word[1].as_deref(), Some("TEST"));
        // a TEST after another's call begins his next over
        assert!(!Sp::invites(&w("KD6GFU JE5LCG TEST"), call, 0.0, None));
        assert!(Sp::invites(&w("TU KD6GFU TEST"), call, 0.0, None));
    }

    #[test]
    fn others_calling_do_not_hold_us_back() {
        let go = |s: &str, since: f64, end: Option<&str>| Sp::invites(&s.split(' ').map(String::from).collect::<Vec<_>>(), "W1XX", since, end);
        // his call out: at once, a TEST that may follow or not
        assert!(go("TU W1XX", 0.0, None) && go("CQ W1XX", 0.0, None) && go("CQ TEST W1XX", 0.0, None));
        // known to come: waited for, not for ever
        assert!(!go("TU W1XX", 0.0, Some("TEST")) && go("TU W1XX TEST", 0.0, Some("TEST")) && go("TU W1XX", TEST_UNITS, Some("TEST")));
        // TU alone: his call may follow
        assert!(!go("TU", 0.0, None) && go("TU", SLOW_UNITS, None) && go("TU", 0.0, Some("TU")) && !go("TU", 60.0, Some("W1XX")));
        // after his TU: his call or a caller's exchange coming, or somebody calling him
        assert!(Sp::goes_on("W", "W1XX") && Sp::goes_on("5N", "W1XX") && Sp::goes_on("E1XX", "W1XX") && !Sp::goes_on("JA", "W1XX"));
        // the runner hears what is left of a call begun over his over
        assert!((heard_part(9.0, 11.0, 10.0) - 0.5).abs() < 1e-9 && heard_part(10.1, 12.0, 10.0) == 1.0 && heard_part(5.0, 9.0, 10.0) == 0.0);
    }

    #[test]
    fn a_ja_runner_sends_his_power_and_never_answers_us() {
        let mut r = Rng::new(3);
        let mut w = World::with_contest(3, "JL1NIE", 0.0, 0, 0, vec![], Pitch::single(), Some(Contest::default()));
        let mut run = Runner::new_ja(&mut r, &w.pitch, 0.0, Some((1, 3)));
        for i in 0..1200 {
            run.step(&mut w, &mut r, i as f64 / 10.0, "JL1NIE");
        }
        let his: Vec<&str> = w.txs.iter().filter(|x| x.who == run.who()).map(|x| x.text.as_str()).collect();
        assert!(his.iter().any(|x| x.contains(&run.exch)), "{his:?}");
        assert!(w.txs.iter().filter(|x| x.who.starts_with("#C")).all(|x| x.text.split(' ').any(|c| contest::is_wve(c) || contest::STATES.contains(&c))));
    }

    #[test]
    fn a_call_still_coming_is_not_completed() {
        let w = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        let mut sp = Sp::new(1, "JL1NIE", 28.0, When::Peek);
        // his call heard whole before: a part of it is his call, but not while he sends it
        sp.mend_call(&w("TEST KV2USW"), "KV2USW", false);
        assert_eq!(sp.mend_call(&w("TU KV"), "KV2USW", true), w("TU KV"));
        assert_eq!(sp.mend_call(&w("TU KV"), "KV2USW", false), w("TU KV2USW"));
        // its end heard, or a word after it: it is over
        assert_eq!(sp.mend_call(&w("TU USW"), "KV2USW", true), w("TU KV2USW"));
        assert_eq!(sp.mend_call(&w("TU KV2 TEST"), "KV2USW", true), w("TU KV2USW TEST"));
    }

    #[test]
    fn a_runner_left_is_not_gone_back_to_at_once() {
        let mut sp = Sp::new(1, "JL1NIE", 28.0, When::Peek);
        sp.make_band();
        let mut seen = std::collections::HashSet::new();
        for k in 0..10 {
            let t = 10.0 * k as f64;
            let call = sp.tuning.clone().expect("somewhere to go").4;
            assert!(seen.insert(call.clone()), "back to {call}");
            let i = sp.band.iter().position(|r| r.call == call).unwrap();
            sp.runner = Some(sp.band.remove(i));
            sp.move_on(t).unwrap();
        }
    }

    #[test]
    fn a_runner_picking_leaves_the_others_callers_on_the_air() {
        let mut sp = Sp::new(1, "JL1NIE", 28.0, When::Peek);
        sp.callers = Some((3, 3));
        let pitch = sp.world.pitch.clone();
        let mut runs: Vec<Runner> = (0..2).map(|_| Runner::new(&mut sp.r, &pitch, 0.0, 0.0, sp.callers)).collect();
        for run in &mut runs {
            run.enter_listen(&mut sp.world, &mut sp.r, 1.0, 0.0);
        }
        let on = |w: &World| w.txs.iter().filter(|x| x.who.starts_with("#C")).count();
        assert_eq!(on(&sp.world), 6);
        runs[0].drop_rival_calls(&mut sp.world, 0.5);
        assert_eq!(on(&sp.world), 3);
    }

    #[test]
    fn his_exchange_after_agn_is_ours() {
        let w = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert_eq!(Sp::repeated(&w("5NN OH"), "JL1NIE"), Some(0));
        assert_eq!(Sp::repeated(&w("JA1XYZ 5NN OH"), "JL1NIE"), None);
        assert_eq!(Sp::repeated(&w("TU KV2USW"), "JL1NIE"), None);
    }

    #[test]
    fn another_call_sharing_ours_is_not_ours() {
        for w in ["JL1NIE", "JL1NHEE", "JL1NI", "L1NIE", "DEJL1NIE", "JL1NIA"] {
            assert!(Sp::is_mine(w, "JL1NIE"), "{w}");
        }
        for w in ["JL1NAB", "JL1NQ", "JL1ABC", "JA1XYZ"] {
            assert!(!Sp::is_mine(w, "JL1NIE") || crate::demo::edit_distance(w, "JL1NIE") <= 1, "{w}");
        }
        assert!(!Sp::is_mine("JL1NAB", "JL1NIE"));
    }

    #[test]
    fn whose_tu_and_whose_call() {
        let chars = |v: &[(&str, f64)]| -> Vec<Ch> {
            v.iter().flat_map(|(w, t)| w.chars().enumerate().map(move |(i, c)| Ch { t: t + 0.1 * i as f64, c }).chain([Ch { t: t + 0.1 * w.len() as f64, c: ' ' }])).collect()
        };
        // the caller's TU, right after the runner's exchange to him
        assert!(Sp::callers_tu(&chars(&[("JA1XYZ", 1.0), ("5NN", 2.0), ("MA", 2.6), ("TU", 3.5)]), 3.6));
        // the runner's, after the caller's exchange, or that lost and the time gone by
        assert!(!Sp::callers_tu(&chars(&[("5NN", 2.0), ("MA", 2.6), ("TU", 3.5), ("5NN", 4.0), ("KW", 4.6), ("TU", 5.5)]), 5.6));
        assert!(!Sp::callers_tu(&chars(&[("5NN", 2.0), ("MA", 2.6), ("TU", 5.5)]), 5.6));
        // the caller's, the state misread; the runner's later on
        assert!(Sp::callers_tu(&chars(&[("JM3AIC", 1.0), ("5NN", 2.0), ("AEN", 2.6), ("TU", 3.5)]), 3.6));
        assert!(!Sp::callers_tu(&chars(&[("JM3AIC", 1.0), ("5NN", 2.0), ("AEN", 2.6), ("TU", 6.0)]), 6.1));
        // the runner's TU run into the caller's exchange, or left with some of it
        let his = |v: &str| {
            let all: Vec<(String, f64)> = v.split(' ').map(|w| (w.to_string(), 0.0)).collect();
            let mut ws = all[Sp::after_exchange(&all, "W5BIZ")..].to_vec();
            Sp::from_his_tu(&mut ws, "W5BIZ");
            ws.into_iter().map(|x| x.0).collect::<Vec<_>>().join(" ")
        };
        for (heard, is) in [("9 1KTU", "TU"), ("599 ATTTU", "TU"), ("5NN TU", "TU"), ("TT TU W5BIZ", "TU W5BIZ"), ("5NN KW TU", "TU"), ("5NN MA", ""), ("CQ W5BIZ TEST", "CQ W5BIZ TEST"), ("W5BIZ TEST JA1XTU", "W5BIZ TEST JA1XTU")] {
            assert_eq!(his(heard), is, "{heard}");
        }
        assert!(Sp::begins("W5B", "W5BIZ") && Sp::begins("W3N", "W3NHP"));
        assert!(!Sp::begins("JM1ZOC", "KN0CLO") && !Sp::begins("JA1XYZ", "W5BIZ"));
        // the TEST of his last over, another's call, his next over begun
        let w = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert!(!Sp::invites(&w("TEST JM1ZOC KN0CLO"), "KN0CLO", 0.0, Some("TEST")));
        assert!(Sp::invites(&w("CQ TEST KN0CLO"), "KN0CLO", 0.0, None));
    }

    #[test]
    fn the_spotted_call_confirmed_by_what_is_heard() {
        let f = |s: &str, call: &str, coming: bool| {
            let mut ws: Vec<(String, f64)> = s.split(' ').map(|w| (w.to_string(), 0.0)).collect();
            Sp::confirm(&mut ws, call, coming);
            ws.into_iter().map(|x| x.0).collect::<Vec<_>>().join(" ")
        };
        assert_eq!(f("TU 44CC TEST", "NB4CC", true), "TU NB4CC TEST");
        assert_eq!(f("TU NU6UETEST", "NU6U", true), "TU NU6U TEST");
        assert_eq!(f("TUV2USW", "KV2USW", true), "TU KV2USW");
        // still coming, another's call, or nothing of his
        assert_eq!(f("TU NB4C", "NB4CC", false), "TU NB4CC");
        assert_eq!(f("TU KV2U", "KV2USW", true), "TU KV2U");
        assert_eq!(f("TU JA1XYZ", "KV2USW", false), "TU JA1XYZ");
        assert_eq!(f("CQ TEST", "KV2USW", false), "CQ TEST");
        assert_eq!(common("44CC", "NB4CC"), 3);
        // another's call, then his next over begun
        assert_eq!(f("JL4AH TEST", "ND2LAC", true), "JL4AH TEST");
        let w = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert!(!Sp::invites(&w("JM3JG TEST"), "NI0P", 20.0, None));
        assert!(Sp::invites(&w("NI0R TEST"), "NI0P", 2.0, None));
    }
}
