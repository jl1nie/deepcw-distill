//! Search and pounce in the contest demo (ARRL International DX CW from Japan): we tune from one
//! W/VE runner to the next and call him as his CQ ends, against other JA stations calling him.
//!
//! The runner (`Runner`): a W/VE station as RBN heard the runners on the contest weekend
//! (`Contest::snr` with no shift, `Contest::wpm`), on our pitch within 20 Hz (we tuned to him).
//! He sends a CQ (`CQ TEST W1XX`, `TEST W1XX`, ...: one style each) or, after a QSO, a TU
//! (`TU W1XX TEST`, `TU`, ...), then listens. Other JA stations (`Rival`, 0-5 waiting when we
//! arrive, more now and then) each call with probability 0.8, 0.2-0.6 s after his over ends (a
//! human's reaction), within 60 Hz of him. He answers once every call heard has ended, 0.2-0.4
//! s later, picking among the calls by when they began and how strong they are at his end:
//! weight exp(-(start - first)/0.25 s + SNR/6 dB) (`pick`): starting 0.25 s sooner is worth 6
//! dB. Our signal at his end and each rival's are drawn alike (8 ± 6 dB).
//!
//! We (`Sp`) know his call from the band map; what we must hear is the end of his CQ, then his
//! answer: our call and his state (`contest::STATES`), or another call. Our call goes out when
//! we judge his over has ended (`When`):
//! - `Oracle`: his over's true end plus 0.2-0.6 s, as the rivals, every time (the reference);
//! - `Human`: a human's ear (`demo::Human`: T -15 dB, 40 Hz and 6 dB, MISS 0.3, as the contest
//!   demo's base; `DISTILLCW_HUMAN` another) copies his words, judged by the rules below with his
//!   carrier's silence and speed known exactly, then 0.2-0.6 s to react; his answers by ear too;
//! - `Confirmed`: the decoder's copy says so: the over (characters with no gap of 1.2 s) holds
//!   his call or CQ/TEST/TU and no exchange (5NN), and his carrier has been off 2 of his units
//!   (`StreamingDecoder::keying`) when it ends in TEST after his call, else 8 (past a word gap:
//!   more may follow);
//! - `Peek`: the same, the copy completed by `StreamingDecoder::peek` while the carrier is off.
//!   Answers are read from the decoder's copy (with the peek, but `Confirmed`) except by `Human`.
//!
//! We send `5NN ATT` (100 W in cut numbers) when he sends our call and a state, `AGN?` once
//! when the state is missing; a QSO counts when he had answered us and the state we logged is
//! his. We move on after a QSO, 3 calls lost or 45 s, and take 5-10 s to find the next runner.

use std::str::FromStr;

use crate::contest::{self, Contest};
use crate::decoder::Error;
use crate::demo::{Fading, Keying, Pitch, Rng, World};
use crate::engine::{Engine, OUT_PITCH};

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
const FAST_UNITS: f64 = 2.0;
const SLOW_UNITS: f64 = 8.0;
const OUR_REACT_S: f64 = 0.05;
/// his carrier off longer than this: he is about to answer the calls he has
const LATE_S: f64 = 1.0;
/// his last word copied longer ago than this (the copy runs 0.3-0.8 s late): too late
const LATE_WORD_S: f64 = 1.8;
const STAY_S: f64 = 45.0;
const LOSSES: u32 = 3;

/// Another JA station calling the runner.
struct Rival {
    call: String,
    f: f64,
    snr_us: f64,
    snr_run: f64,
    kp: Keying,
}

/// A call the runner may hear: a rival's (index) or ours (None).
#[derive(Clone)]
struct Call {
    who: Option<usize>,
    t0: f64,
    t1: f64,
    snr_run: f64,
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
    our_snr: f64,
    phase: Phase,
    calls: Vec<Call>,
    /// our transmissions already taken into account (their start)
    seen_ours: f64,
    /// he answered us and got our exchange
    pub worked_us: bool,
    /// end of his last inviting over (the truth, for the record)
    pub te: f64,
}

const CQ: &[&str] = &["CQ TEST {c}", "TEST {c}", "{c} TEST", "CQ {c} TEST"];
const TU: &[&str] = &["TU {c} TEST", "TU {c}", "TU", "{c} TEST"];

impl Runner {
    fn new(r: &mut Rng, pitch: &Pitch, t: f64) -> Self {
        let c = Contest { snr_shift: 0.0, ..Contest::default() };
        let call = contest::wve_call(r);
        let qth = contest::state_of(r, &call);
        let snr = c.snr(r);
        let kp = Keying::exact(c.wpm(r));
        let fade = if contest::east_coast(&call) && r.random() < c.flutter {
            let fd = r.uniform(5.0, 15.0);
            Some(Fading::new(r, fd))
        } else if r.random() < 0.3 {
            None
        } else {
            let fd = r.uniform(0.05f64.ln(), 1.0f64.ln()).exp();
            Some(Fading::new(r, fd))
        };
        let f = pitch.center + r.uniform(-20.0, 20.0);
        let n = r.below(6);
        let rivals = (0..n).map(|_| Rival::new(r, f)).collect();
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
            our_snr,
            phase: Phase::Invite { at: t + r.uniform(0.5, 3.0), tu: false },
            calls: vec![],
            seen_ours: t,
            worked_us: false,
            te: f64::NEG_INFINITY,
        }
    }

    fn who(&self) -> String {
        format!("#R{}", self.call)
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
                    self.enter_listen(w, r, te);
                }
            }
            Phase::Listen { te, react } => {
                for (t0, t1, text) in self.ours(w, t) {
                    if t0 >= te - 0.3 && text.split_whitespace().any(|x| x == my) {
                        self.calls.push(Call { who: None, t0, t1, snr_run: self.our_snr });
                    }
                }
                let started: Vec<Call> = self.calls.iter().filter(|c| c.t0 <= t).cloned().collect();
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
                trace(|| format!("{t:7.2} runner picks among {:?}", started.iter().map(|c| (c.who, (c.t0 * 100.0).round() / 100.0, c.snr_run.round())).collect::<Vec<_>>()));
                let Some(c) = pick(r, &started) else {
                    self.phase = Phase::Invite { at: t, tu: false };
                    return;
                };
                let (who, call) = match c.who {
                    None => (Who::Us, my.to_string()),
                    Some(i) => (Who::Rival(i), self.rivals[i].call.clone()),
                };
                let end = self.over(w, r, &format!("{call} 5NN {}", self.qth), t);
                self.phase = Phase::Answered { who, end, tries: 1, rival_end: None, react: r.uniform(0.2, 0.4) };
            }
            Phase::Answered { who: Who::Rival(i), end, tries, rival_end, react } => match rival_end {
                None => {
                    let a = end + r.uniform(0.3, 0.6);
                    let rv = &self.rivals[i];
                    let e = w.put(format!("#C{}", rv.call), "TU 5NN ATT", a, rv.f, rv.snr_us, &rv.kp.clone(), None, r);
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
                    if text.contains("5NN") {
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

    fn enter_listen(&mut self, w: &mut World, r: &mut Rng, te: f64) {
        self.te = te;
        if r.random() < 0.3 {
            let rv = Rival::new(r, self.f);
            self.rivals.push(rv);
        }
        self.calls.clear();
        for (i, rv) in self.rivals.iter().enumerate() {
            if r.random() >= 0.8 {
                continue;
            }
            let t0 = te + r.uniform(0.2, 0.6);
            let text = if r.random() < 0.1 { format!("{0} {0}", rv.call) } else { rv.call.clone() };
            let t1 = w.put(format!("#C{}", rv.call), &text, t0, rv.f, rv.snr_us, &rv.kp.clone(), None, r);
            self.calls.push(Call { who: Some(i), t0, t1, snr_run: rv.snr_run });
        }
        self.phase = Phase::Listen { te, react: r.uniform(0.2, 0.4) };
    }

    /// Rival calls not begun by t are not sent.
    fn drop_rival_calls(&mut self, w: &mut World, t: f64) {
        w.txs.retain(|x| !(x.who.starts_with("#C") && x.t0 > t));
        self.calls.retain(|c| c.t0 <= t);
    }

    /// Gone: his and his rivals' transmissions leave our receiver.
    fn leave(&self, w: &mut World) {
        let me = self.who();
        w.txs.retain(|x| x.who != me && !x.who.starts_with("#C"));
    }
}

impl Rival {
    fn new(r: &mut Rng, f: f64) -> Self {
        let pre = ["JA", "JH", "JR", "JE", "JF", "JG", "JI", "JJ", "JK", "JL", "JM", "JN", "JO", "JP", "JQ", "JS", "7K", "7L"];
        let sfx: String = (0..2 + r.below(2)).map(|_| (b'A' + r.below(26) as u8) as char).collect();
        let call = format!("{}{}{}", pre[r.below(pre.len())], r.below(10), sfx);
        Self { call, f: f + r.uniform(-60.0, 60.0), snr_us: r.uniform(5.0, 30.0), snr_run: 8.0 + 6.0 * r.normal(), kp: Keying::exact(r.uniform(24.0, 34.0)) }
    }
}

fn trace(f: impl FnOnce() -> String) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("DISTILLCW_SP_TRACE").is_ok()) {
        eprintln!("{}", f());
    }
}

/// The runner's pick: earlier and stronger calls weigh more; one under -6 dB is not heard.
fn pick(r: &mut Rng, calls: &[Call]) -> Option<Call> {
    let first = calls.iter().map(|c| c.t0).fold(f64::INFINITY, f64::min);
    let wts: Vec<f64> = calls.iter().map(|c| if c.snr_run < -6.0 { 0.0 } else { (-(c.t0 - first) / 0.25 + c.snr_run / 6.0).exp() }).collect();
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
    /// QSOs logged wrong (another was answered, or the state is wrong)
    pub busts: usize,
    /// our call's start after his over's true end, s
    pub delays: Vec<f64>,
    /// calls sent while he was not listening (too early or too late)
    pub off_turn: usize,
    /// inviting overs ending while we were waiting for one
    pub chances: usize,
}

enum Ours {
    Tuning { until: f64 },
    Hunt,
    /// our call went out, ending at `end`
    Calling { end: f64, agn: bool },
    /// our exchange went out, ending at `end`
    Logged { end: f64, ok: bool },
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
    pub my: String,
    pub runner: Option<Runner>,
    pub stats: Stats,
    kp: Keying,
    r: Rng,
    ours: Ours,
    since: f64,
    losses: u32,
    copied: Vec<Ch>,
    /// the last word of his inviting overs so far (this runner)
    end_word: [Option<String>; 2],
    /// the hunt's last look (trace)
    why: String,
    /// a chance being watched (trace)
    chance: Option<f64>,
    /// the human's ear (`When::Human`)
    ear: crate::demo::Human,
    /// `When::Human`: when he will call on the over he has judged ended
    human_at: Option<f64>,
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

impl Sp {
    pub fn new(seed: u64, my: &str, wpm: f64, when: When) -> Self {
        let world = World::with_contest(seed, my, 0.0, 0, 0, vec![], Pitch::single(), Some(Contest::default()));
        Self {
            world,
            when,
            my: my.into(),
            runner: None,
            stats: Stats::default(),
            kp: Keying::exact(wpm),
            r: Rng::new(seed ^ 0x5a_9e11),
            ours: Ours::Tuning { until: 1.0 },
            since: 0.0,
            losses: 0,
            copied: vec![],
            end_word: [None, None],
            why: String::new(),
            chance: None,
            await_exch: None,
            ear: std::env::var("DISTILLCW_HUMAN").ok().and_then(|v| crate::demo::Human::parse(&v)).unwrap_or(crate::demo::Human { t: -15.0, sep: 40.0, cap: 6.0, miss: 0.3, flutter: 0.0 }),
            human_at: None,
            confirmed_until: 0.0,
            done_before: 0.0,
            human: (f64::NEG_INFINITY, 0.3),
            t: 0.0,
        }
    }

    pub fn t(&self) -> f64 {
        self.t
    }

    /// Advance 0.1 s: the receiver audio and our sidetone (as `Demo::audio`).
    pub fn audio(&mut self) -> (Vec<f32>, Vec<f32>) {
        self.t = ((self.t + 0.1) * 10.0).round() / 10.0;
        if let Some(run) = self.runner.as_mut() {
            let te = run.te;
            run.step(&mut self.world, &mut self.r, self.t, &self.my);
            if run.te != te && matches!(self.ours, Ours::Hunt) {
                self.stats.chances += 1;
                self.chance = Some(run.te);
            }
        }
        self.world.advance(self.t)
    }

    fn send(&mut self, text: &str, t0: f64) -> f64 {
        self.done_before = t0;
        let t1 = self.world.send_own(text, t0, &self.kp);
        trace(|| format!("{t0:7.2}-{t1:7.2} we: {text}"));
        t1
    }

    /// The decoder's characters since the last look, and with `peek` what its peek adds while
    /// the carrier is off.
    fn read(&mut self, e: &mut Engine, peek: bool) -> Result<Vec<Ch>, Error> {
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
        let mut all = self.copied.clone();
        if peek && ch.dec.keying_at(Some(OUT_PITCH)).is_some_and(|(off, unit)| off >= FAST_UNITS * unit) {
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

    /// Whether the over invites a call now, given how long his carrier has been off. It may end
    /// at once (`FAST_UNITS`) after TEST following his call, or after the word his inviting
    /// overs have ended with so far (`end_word`); else only past a word gap (`SLOW_UNITS`).
    /// The over must end in a whole word of his (his call, TEST or TU: not a partial, not CQ),
    /// and hold his call unless it is TU alone.
    /// A word over (`Hunt`) after the last exchange in it (`5NN` and the word after: another's
    /// exchange run into his TU), his call and TEST read with a character wrong taken as such.
    fn his_words(words: &[String], call: &str) -> Vec<String> {
        let from = words.iter().rposition(|w| w.contains("5NN")).map_or(0, |i| i + 2);
        let near = |w: &str, to: &str| w == to || (w.len() + 1 >= to.len() && crate::demo::edit_distance(w, to) <= 1);
        words
            .iter()
            .skip(from)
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

    fn invites(words: &[String], call: &str, off_units: f64, end_word: Option<&str>) -> bool {
        if words.is_empty() || words.iter().any(|w| w.contains("5NN")) {
            return false;
        }
        let pos_call = words.iter().position(|w| w == call);
        let last = words.last().map(String::as_str).unwrap_or("");
        if !(last == call || last == "TEST" || last == "TU") || (pos_call.is_none() && words.len() != 1) {
            return false;
        }
        // TEST after his call ends it; so does his call after TEST (no style sends TEST twice)
        let test_before = words.iter().position(|w| w == "TEST").is_some_and(|p| p + 1 < words.len());
        if (last == "TEST" && pos_call.is_some_and(|p| p + 1 < words.len())) || (last == call && test_before) || end_word == Some(last) {
            return off_units >= FAST_UNITS;
        }
        off_units >= SLOW_UNITS
    }

    /// His overs after a QSO (TU first) end apart from his CQs (`TU W1XX TEST` after `CQ TEST
    /// W1XX`): which one an over is.
    fn kind(words: &[String]) -> usize {
        usize::from(words.first().is_some_and(|w| w == "TU"))
    }

    /// The word an inviting over ended with, kept for the next ones: the last of his call, TEST
    /// or TU in it (the calls of others may follow).
    fn learn(&mut self, words: &[String], call: &str) {
        if let Some(w) = words.iter().rev().find(|w| *w == call || *w == "TEST" || *w == "TU") {
            self.end_word[Self::kind(words)] = Some(w.clone());
        }
    }

    /// The operator reads the decoder and acts.
    pub fn listen(&mut self, e: &mut Engine) -> Result<(), Error> {
        let t = self.t;
        match self.ours {
            Ours::Tuning { until } => {
                if t >= until {
                    let run = Runner::new(&mut self.r, &self.world.pitch, t);
                    e.set_single(run.f)?;
                    self.runner = Some(run);
                    self.stats.runners += 1;
                    self.copied.clear();
                    self.end_word = [None, None];
                    self.await_exch = None;
                    self.done_before = t;
                    self.since = t;
                    self.losses = 0;
                    self.ours = Ours::Hunt;
                }
                return Ok(());
            }
            Ours::Hunt => {
                let call = self.runner.as_ref().unwrap().call.clone();
                if t - self.since > STAY_S || self.losses >= LOSSES {
                    return self.move_on(t);
                }
                let go = match self.when {
                    When::Human => self.human_hunt(t, &call),
                    When::Oracle => {
                        let run = self.runner.as_ref().unwrap();
                        match run.listening_since() {
                            Some(te) if te > self.human.0 => {
                                if self.human.1 < 0.0 {
                                    self.human.1 = self.r.uniform(0.2, 0.6);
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
                        let kq = e.channels.first().and_then(|c| c.dec.keying_at(Some(OUT_PITCH)));
                        let off = kq.map_or(0.0, |(off, unit)| off / unit);
                        // past 1 s of his silence he is about to answer: too late, wait for the
                        // next one
                        let late = kq.is_some_and(|(off, _)| off > LATE_S);
                        // he answered another: the over before it invited, and ended so
                        if let Some((words, t_first, t_last)) = Self::last_over(&chars, self.done_before) {
                            if words.iter().any(|w| w == "5NN") && !words.iter().any(|w| w == "TU") {
                                if let Some((prev, _, _)) = Self::last_over(&chars.iter().filter(|x| x.t < t_first).cloned().collect::<Vec<_>>(), self.done_before - 30.0) {
                                    self.learn(&prev, &call);
                                }
                                let _ = t_last;
                            }
                        }
                        // his words (after any exchange, misread ones mended), then the calls of
                        // others after his over taken off: his over ends before them
                        let all = Self::over_words(&chars, self.done_before).unwrap_or_default();
                        let names = Self::his_words(&all.iter().map(|x| x.0.clone()).collect::<Vec<_>>(), &call);
                        let k = all.len() - names.len();
                        let mut ws: Vec<(String, f64)> = names.into_iter().zip(all[k..].iter().map(|x| x.1)).collect();
                        let my = self.my.clone();
                        while ws.last().is_some_and(|(w, _)| w != &call && w != "TEST" && w != "TU" && crate::demo::is_call(w, &my)) {
                            ws.pop();
                        }
                        let t_his = ws.last().map_or(f64::NEG_INFINITY, |x| x.1);
                        self.why = format!("{:?} off {off:.1} units, his last word {:.1} s ago, late {late}, await {:?}, end word {:?}", ws.iter().map(|x| &x.0).collect::<Vec<_>>(), t - t_his, self.await_exch, self.end_word);
                        let words: Vec<String> = ws.into_iter().map(|x| x.0).collect();
                        match Self::last_over(&chars, self.done_before).map(|o| (words, o.1, o.2)) {
                            Some((words, _, t_last)) if !words.is_empty() && t - t_his < LATE_WORD_S && !late => {
                                let his = words.iter().any(|w| w == &call || w == "TEST");
                                match self.await_exch {
                                    // another was answered: his exchange comes first (its TU is
                                    // not the runner's), then the runner's TU
                                    Some(t0) if !his && t - t0 < 8.0 => {
                                        if words.iter().any(|w| w == "5NN") && off >= SLOW_UNITS {
                                            self.done_before = t_last;
                                            self.await_exch = None;
                                        }
                                        false
                                    }
                                    _ => {
                                        let go = Self::invites(&words, &call, off, self.end_word[Self::kind(&words)].as_deref());
                                        if go {
                                            self.await_exch = None;
                                            self.learn(&words, &call);
                                        }
                                        go
                                    }
                                }
                            }
                            _ => false,
                        }
                    }
                };
                if let Some(te) = self.chance {
                    if go {
                        self.chance = None;
                    } else if t >= te + 1.0 {
                        let run = self.runner.as_ref().unwrap();
                        trace(|| format!("{t:7.2} missed ({} {:.0} dB {:.0} wpm, over ended {te:.2}): {}", run.call, run.snr, run.kp.wpm, self.why));
                        self.chance = None;
                    }
                }
                if go {
                    if let Some((w, _, _)) = Self::last_over(&self.copied, self.done_before) {
                        let run = self.runner.as_ref().unwrap();
                        trace(|| format!("{t:7.2} go on {w:?} (runner listening: {:?}, end word {:?})", run.listening_since(), self.end_word));
                    }
                    let t0 = t + if matches!(self.when, When::Human | When::Oracle) { 0.0 } else { OUR_REACT_S };
                    let my = self.my.clone();
                    let end = self.send(&my, t0);
                    let run = self.runner.as_ref().unwrap();
                    self.stats.calls += 1;
                    self.stats.delays.push(t0 - run.te);
                    if run.listening_since().is_none() {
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
                let over = if self.when == When::Human {
                    // by ear: his next transmission, once over, 0.3 s to take it in
                    let who = self.runner.as_ref().unwrap().who();
                    match self.world.heard_by(&self.ear, &who, t, after) {
                        Some((ws, t1, _)) if t >= t1 + 0.3 => {
                            Some((ws.into_iter().map(|x| x.0.unwrap_or_else(|| "?".into())).collect::<Vec<_>>(), after, t1))
                        }
                        _ => None,
                    }
                } else {
                    let off = e.channels.first().and_then(|c| c.dec.keying_at(Some(OUT_PITCH)));
                    let ended = off.is_some_and(|(off, unit)| off >= SLOW_UNITS * unit && (peek || self.confirmed_until >= t - off));
                    Self::last_over(&copied, after).filter(|_| ended)
                };
                // nothing of his heard yet
                let nothing = if self.when == When::Human {
                    let who = self.runner.as_ref().unwrap().who();
                    self.world.heard_by(&self.ear, &who, t, after).is_none()
                } else {
                    copied.iter().all(|x| x.c == ' ')
                };
                trace(|| format!("{t:7.2} calling: confirmed to {:.2}, copied after {after:.2}: {:?}", self.confirmed_until, copied.iter().map(|x| format!("{}@{:.2}", x.c, x.t)).collect::<Vec<_>>().join(" ")));
                if let Some(o) = &over {
                    trace(|| format!("{t:7.2} we read his answer: {:?}", o.0));
                }
                let Some((words, _, t_last)) = over else {
                    // nothing heard in 4 s, or no end to it in 12
                    if (nothing && t > after + 4.0) || t > after + 12.0 {
                        self.lost(t);
                    }
                    return Ok(());
                };
                if words.iter().any(|w| w == &self.my) {
                    let i = words.iter().position(|w| w == &self.my).unwrap();
                    let state = words[i + 1..].iter().find(|w| contest::STATES.contains(&w.as_str())).cloned();
                    match state {
                        Some(st) => {
                            let run = self.runner.as_ref().unwrap();
                            let ok = run.answering() == Some(Who::Us) && st == run.qth;
                            let end = self.send("5NN ATT", t + OUR_REACT_S);
                            self.ours = Ours::Logged { end, ok };
                        }
                        None if !agn => {
                            let end = self.send("AGN?", t + OUR_REACT_S);
                            self.ours = Ours::Calling { end, agn: true };
                        }
                        None => self.lost(t),
                    }
                    if self.runner.as_ref().unwrap().answering() == Some(Who::Us) && !agn {
                        self.stats.wins += 1;
                    }
                } else if words.iter().any(|w| w == "5NN") {
                    // another was answered: his exchange, then the runner's TU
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
            Ours::Logged { end, ok } => {
                if t >= end + 0.5 {
                    if ok {
                        self.stats.qsos += 1;
                    } else {
                        self.stats.busts += 1;
                    }
                    return self.move_on(t);
                }
            }
        }
        Ok(())
    }

    /// `When::Human`: his latest transmission as the ear copies it, judged by the decoder modes'
    /// rules (his carrier's silence known exactly, his speed too); he calls a reaction after he
    /// judges it ended, unless that is over a second after it.
    fn human_hunt(&mut self, t: f64, call: &str) -> bool {
        if let Some(at) = self.human_at {
            if t >= at {
                self.human_at = None;
                return true;
            }
            return false;
        }
        let who = self.runner.as_ref().unwrap().who();
        let Some((ws, t1, dit)) = self.world.heard_by(&self.ear, &who, t, self.done_before) else { return false };
        let Some(&(_, last_end)) = ws.last() else { return false };
        let words: Vec<String> = ws.into_iter().map(|x| x.0.unwrap_or_else(|| "?".into())).collect();
        let words = Self::his_words(&words, call);
        // his carrier off since his last word: past a word gap inside the transmission he keys
        // again
        let off = if t >= t1 { (t - t1) / dit } else if (t - last_end) / dit < 7.0 { (t - last_end) / dit } else { 0.0 };
        if t - last_end > LATE_S {
            return false;
        }
        if Self::invites(&words, call, off, self.end_word[Self::kind(&words)].as_deref()) {
            self.learn(&words, call);
            self.human_at = Some(t + self.r.uniform(0.2, 0.6));
        }
        false
    }

    fn lost(&mut self, t: f64) {
        self.done_before = t;
        self.lost_keep(t);
    }

    fn lost_keep(&mut self, _t: f64) {
        self.human_at = None;
        self.losses += 1;
        self.human.1 = self.r.uniform(0.2, 0.6);
        self.ours = Ours::Hunt;
    }

    fn move_on(&mut self, t: f64) -> Result<(), Error> {
        if let Some(run) = self.runner.take() {
            run.leave(&mut self.world);
        }
        self.human = (f64::NEG_INFINITY, self.r.uniform(0.2, 0.6));
        self.human_at = None;
        self.ours = Ours::Tuning { until: t + self.r.uniform(5.0, 10.0) };
        Ok(())
    }

    /// QSOs an hour so far.
    pub fn rate(&self) -> f64 {
        self.stats.qsos as f64 * 3600.0 / self.t.max(1.0)
    }
}
