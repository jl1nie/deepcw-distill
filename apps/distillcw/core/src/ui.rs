//! What a window shows, shared by the Tauri GUI and the web (WASM) build: the snapshot sent
//! about ten times a second (new waterfall rows, each channel's new decoder-input frames and its
//! text, closed channels, the demo's state and the picker's advice), the demo as the GUI runs it,
//! and the picker for a receive-only source.

use std::collections::HashMap;

use serde::Serialize;

use crate::decoder::Error;
use crate::demo::{edit_distance, Demo, Listener, PickAdvice, PickView, Picker, Pitch, Qso, Rounds, Sent, State, Stats};
use crate::engine::{Closed, Engine, Line, Mode, WF_FFT};
use crate::sp::{Sp, When};
use crate::FS;

#[derive(Serialize, Clone)]
pub struct ChannelDto {
    pub id: u64,
    pub f: f64,
    pub pinned: bool,
    pub level_db: f64,
    pub resets: usize,
    pub lines: Vec<Line>,
    /// new decoder-input frames, row-major [rows × 65], 0..255 = log1p(|X|/noise) × 40
    pub spec: Vec<u8>,
}

#[derive(Serialize, Clone)]
pub struct Snapshot {
    pub t: f64,
    pub mode: Mode,
    /// engine CPU time / audio time
    pub load: f64,
    /// new waterfall rows, dB, bins of FS/WF_FFT Hz from 0
    pub wf: Vec<Vec<i16>>,
    pub wf_df: f64,
    pub channels: Vec<ChannelDto>,
    pub closed: Vec<Closed>,
    pub pos: Option<f64>,
    pub duration: Option<f64>,
    pub demo: Option<DemoDto>,
    /// whom to pick up: the picker's advice and this round's calls and fragments
    pub pick: Option<PickDto>,
}

#[derive(Serialize, Clone)]
pub struct PickDto {
    #[serde(flatten)]
    pub view: PickView,
    /// demo: the truth for each word (same order) and the callers not copied
    pub truth: Option<PickTruth>,
}

#[derive(Serialize, Clone)]
pub struct PickTruth {
    /// per word: copied right (a call) or part of a real call (a fragment)
    pub ok: Vec<bool>,
    /// per word: the caller it was most likely (None: nobody close)
    pub call: Vec<Option<String>>,
    /// stations that sent their call this round and were not copied (once the burst is over)
    pub missed: Vec<OnAir>,
}

#[derive(Serialize, Clone)]
pub struct OnAir {
    pub call: String,
    pub f: f64,
    pub snr: f64,
    pub wpm: f64,
    pub text: String,
}

#[derive(Serialize, Clone)]
pub struct DemoDto {
    /// "pileup" or "single"
    pub kind: &'static str,
    /// a contest run (worked as "single"): the log carries each station's state
    pub contest: bool,
    pub my: String,
    pub wpm: f64,
    pub state: String,
    pub stats: Stats,
    /// what we are sending now, if anything
    pub sending: Option<Sent>,
    pub sends: Vec<Sent>,
    pub log: Vec<Qso>,
    /// truth: stations transmitting now
    pub on_air: Vec<OnAir>,
    /// pileup: callers waiting; snp: stations on the band
    pub waiting: usize,
    /// where the callsigns come from
    pub calls_from: String,
    /// the station we are answering now: (call as we copied it, frequency)
    pub working: Option<(String, f64)>,
    /// the band the callers fall in, Hz
    pub band: (f64, f64),
    /// the engine channel of that station (it may have closed since)
    pub working_ch: Option<u64>,
    /// search and pounce (kind "snp")
    pub snp: Option<SnpDto>,
}

/// The search-and-pounce demo's own figures.
#[derive(Serialize, Clone)]
pub struct SnpDto {
    /// we call on the decoder's copy completed by its peek (else on its final copy)
    pub peek: bool,
    /// the runner we are on (None: tuning to the next)
    pub runner: Option<String>,
    /// his inviting overs ending while we waited for one; our calls; calls he answered
    pub chances: usize,
    pub calls: usize,
    pub won: usize,
    /// our call's start after his over's true end, median, s
    pub delay: Option<f64>,
    /// our last call to him: its pitch from his, Hz (moved away from the others calling him),
    /// and when it went out, s
    pub call_df: Option<(f64, f64)>,
    /// the frequency we are on, kHz, and whether we came from a spot (else by tuning)
    pub freq_khz: f64,
    pub by_spot: bool,
}

/// The picker as measured best (2026-12-13): the earliest of the sure, clear and unambiguous
/// calls; a call copied twice gets no credit (calling twice is bad manners).
pub fn picker_rule() -> crate::demo::Crowd {
    let mut c = crate::demo::Crowd::off();
    c.reliable_first = true;
    c.twice_ok = false;
    c
}

/// Our call in the app's demo unless the operator sets another (⚙ Demo: My call).
pub const DEFAULT_MY_CALL: &str = "JL1NIE";

/// Stations calling at once in a demo: the most that can be set.
pub const MAX_CALLERS: usize = 30;

/// A call the operator typed, as the demo sends it: upper case, letters, digits and "/" only;
/// the default when nothing is left.
pub fn my_call(s: &str) -> String {
    let c: String = s.trim().to_ascii_uppercase().chars().filter(|c| c.is_ascii_alphanumeric() || *c == '/').collect();
    if c.is_empty() { DEFAULT_MY_CALL.into() } else { c }
}

/// Our power as the operator typed it, as the contest demo sends it: upper case, letters and
/// digits only, 5 at most; "ATT" when nothing is left.
pub fn my_power(s: &str) -> String {
    let p: String = s.to_ascii_uppercase().chars().filter(char::is_ascii_alphanumeric).take(5).collect();
    if p.is_empty() { crate::contest::Contest::default().power } else { p }
}

/// The demo as the GUI runs it, and whether it is the few-caller one worked in single mode.
pub struct DemoRun {
    pub d: Box<Demo>,
    pub few: bool,
    /// a contest run (ARRL DX CW from Japan; worked with the single decoder, as `few`)
    pub contest: bool,
    /// where the callsigns come from
    pub calls_from: String,
    /// the contest in search and pounce instead (`crate::sp`): `d` is then unused
    pub sp: Option<Box<Sp>>,
}

impl DemoRun {
    /// The contest in search and pounce: we call W/VE runners (`crate::sp`); `peek`: on the
    /// decoder's copy completed by its peek, else on its final copy.
    pub fn snp(seed: u64, wpm: f64, my: &str, peek: bool) -> Self {
        let mut r = Self::new(seed, 0.0, wpm, true, true, my, vec![], "made-up calls".into());
        r.sp = Some(Box::new(Sp::new(seed, &my_call(my), wpm, if peek { When::Peek } else { When::Confirmed })));
        r
    }

    /// Stations calling at once, least and most, as the operator set them for this demo (S&P: the
    /// other stations calling the runner; else those calling us: `World::set_callers`).
    pub fn with_callers(mut self, callers: Option<(usize, usize)>) -> Self {
        let Some((lo, hi)) = callers else { return self };
        let hi = hi.max(lo).min(MAX_CALLERS);
        let lo = lo.min(hi);
        match self.sp.as_mut() {
            Some(sp) => sp.callers = Some((lo, hi)),
            None => self.d.world.set_callers(lo, hi),
        }
        self
    }

    /// The contest: what we send for our power, as typed (`my_power`).
    pub fn with_power(mut self, power: &str) -> Self {
        let p = my_power(power);
        if let Some(sp) = self.sp.as_mut() {
            sp.power = p.clone();
        }
        if let Some(c) = self.d.op.contest.as_mut() {
            c.power = p;
        }
        self
    }

    /// S&P: other W/VE runners heard near the one we are on, least and most.
    pub fn with_nearby(mut self, nearby: Option<(usize, usize)>) -> Self {
        if let (Some(sp), Some((lo, hi))) = (self.sp.as_mut(), nearby) {
            let hi = hi.max(lo).min(crate::sp::MAX_NEARBY);
            sp.nearby = (lo.min(hi), hi);
        }
        self
    }

    /// `calls`: real callsigns (empty: made-up ones), `calls_from` says where they came from.
    /// few: a quiet frequency, a few callers at a time, worked with the single decoder; else a
    /// pileup worked by the skimmer.
    /// `my`: our call as typed (`my_call`).
    /// `contest`: a contest run instead (`crate::contest`), worked as `few`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(seed: u64, rate: f64, wpm: f64, few: bool, contest: bool, my: &str, calls: Vec<String>, calls_from: String) -> Self {
        let my = my_call(my);
        let few = few || contest;
        let mut r = if contest {
            let c = Some(crate::contest::Contest::default());
            DemoRun { d: Box::new(Demo::with_contest(seed, &my, wpm, rate, 2, 3, calls, Pitch::single(), c)), few, contest, calls_from, sp: None }
        } else if few {
            DemoRun { d: Box::new(Demo::new(seed, &my, wpm, rate, 4, 3, calls, Pitch::single())), few, contest, calls_from, sp: None }
        } else {
            DemoRun { d: Box::new(Demo::new(seed, &my, wpm, rate, 60, 10, calls, Pitch::pileup())), few, contest, calls_from, sp: None }
        };
        r.d.op.picker.crowd = picker_rule();
        r.d.op.picker.theta = if few { Picker::THETA_SINGLE } else { Picker::THETA_PILEUP };
        r
    }

    /// The band the demo's callers fall in, Hz (the engine's lo..hi).
    pub fn band(few: bool) -> (f64, f64) {
        if few { Pitch::single().band() } else { Pitch::pileup().band() }
    }

    /// The next block of band audio (3200 Hz) and our own sidetone.
    pub fn audio(&mut self) -> (Vec<f32>, Vec<f32>) {
        match self.sp.as_mut() {
            Some(sp) => sp.audio(),
            None => self.d.audio(),
        }
    }

    /// The operator reads what the engine copied and acts on it.
    pub fn listen(&mut self, e: &mut Engine) -> Result<(), Error> {
        match self.sp.as_mut() {
            Some(sp) => sp.listen(e),
            None => self.d.listen(e),
        }
    }

    fn snp_dto(&self, sp: &Sp, e: Option<&Engine>) -> DemoDto {
        let t = sp.t();
        let tail = |n: usize, len: usize| len.saturating_sub(n);
        let s = &sp.stats;
        let stats = Stats { qsos: s.qsos, busts: s.busts, exch_wrong: s.exch_wrong, ..Stats::default() };
        let mut delays = s.delays.clone();
        delays.sort_by(f64::total_cmp);
        let run = sp.runner.as_ref();
        DemoDto {
            kind: "snp",
            contest: true,
            my: sp.my.clone(),
            wpm: sp.wpm(),
            state: sp.state_name().into(),
            stats,
            sending: sp.sends.last().filter(|x| t < x.t1 + 0.3).cloned(),
            sends: sp.sends[tail(40, sp.sends.len())..].to_vec(),
            log: sp.log[tail(200, sp.log.len())..].to_vec(),
            // the runner and the JA stations calling him ('#R' / '#C'); the other runners ('#N', '#')
            on_air: sp
                .world
                .on_air(t)
                .into_iter()
                // the band's stations within the waterfall's span
                .filter(|x| { let (lo, hi) = sp.world.pitch.band(); x.f >= lo && x.f <= hi })
                .map(|x| OnAir { call: x.who.trim_start_matches("#R").trim_start_matches("#C").trim_start_matches("#N").trim_start_matches('#').into(), f: x.f, snr: x.snr, wpm: x.wpm, text: x.text.clone() })
                .collect(),
            waiting: sp.rivals(),
            calls_from: "made-up calls".into(),
            working: run.map(|r| (r.call.clone(), r.f)),
            band: sp.world.pitch.band(),
            working_ch: e.and_then(|e| e.channels.first().map(|c| c.id)),
            snp: Some(SnpDto {
                peek: sp.when == When::Peek,
                runner: run.map(|r| r.call.clone()),
                chances: s.chances,
                calls: s.calls,
                won: s.wins,
                delay: delays.get(delays.len() / 2).copied(),
                call_df: sp.our_call(),
                freq_khz: sp.freq_khz(),
                by_spot: !sp.tune,
            }),
        }
    }

    pub fn dto(&self) -> DemoDto {
        if let Some(sp) = &self.sp {
            return self.snp_dto(sp, None);
        }
        let d = &self.d;
        let (t, op) = (d.t(), &d.op);
        let tail = |n: usize, len: usize| len.saturating_sub(n);
        DemoDto {
            kind: if self.few { "single" } else { "pileup" },
            contest: self.contest,
            my: op.my.clone(),
            wpm: op.keying.wpm,
            state: serde_json::to_value(op.state).ok().and_then(|v| v.as_str().map(String::from)).unwrap_or_default(),
            stats: op.stats.clone(),
            sending: op.sends.last().filter(|s| t < s.t1 + 0.3).cloned(),
            sends: op.sends[tail(40, op.sends.len())..].to_vec(),
            log: op.log[tail(200, op.log.len())..].to_vec(),
            on_air: d.world.on_air(t).into_iter().map(|x| OnAir { call: x.who.clone(), f: x.f, snr: x.snr, wpm: x.wpm, text: x.text.clone() }).collect(),
            waiting: d.world.pool.len(),
            calls_from: self.calls_from.clone(),
            working: (op.state == State::Exchange).then(|| (op.sent.clone(), op.lock_f.unwrap_or(0.0))),
            band: d.world.pitch.band(),
            working_ch: if op.state == State::Exchange { op.lock_ch } else { None },
            snp: None,
        }
    }

    /// The picker's view with the demo's truth: the station picked up is the one the operator
    /// works, until it logs it; and who really called this round.
    pub fn pick(&self, e: &Engine) -> PickDto {
        let op = &self.d.op;
        if self.sp.is_some() {
            return PickDto { view: op.picker.view(e.t()), truth: None };
        }
        let mut v = op.picker.view(e.t());
        v.picked = (op.state == State::Exchange)
            .then(|| PickAdvice { text: op.sent.clone(), f: op.lock_f.unwrap_or(0.0), ch: op.lock_ch, partial: false });
        self.pick_truth(v)
    }

    fn pick_truth(&self, v: PickView) -> PickDto {
        let d = &self.d;
        let t = d.t();
        let round: Vec<_> = d.world.txs.iter().filter(|x| !x.who.is_empty() && x.t1 >= v.from - 0.5 && x.t0 <= t).collect();
        let mut ok = vec![];
        let mut call = vec![];
        for w in &v.words {
            if w.call {
                let near = round.iter().map(|x| (edit_distance(&w.text, &x.who), &x.who)).min();
                ok.push(near.is_some_and(|(n, _)| n == 0));
                call.push(near.filter(|(n, _)| *n <= 3).map(|(_, c)| c.clone()));
            } else {
                let hit = round.iter().find(|x| x.who.contains(&w.text));
                ok.push(hit.is_some());
                call.push(hit.map(|x| x.who.clone()));
            }
        }
        let missed = if v.over {
            // once per caller (a caller may send twice in a round, not always back to back)
            let mut seen = std::collections::HashSet::new();
            round
                .iter()
                .filter(|x| x.text.split_whitespace().any(|k| k == x.who) && !v.words.iter().any(|w| w.text == x.who))
                .filter(|x| seen.insert(x.who.clone()))
                .map(|x| OnAir { call: x.who.clone(), f: x.f, snr: x.snr, wpm: x.wpm, text: x.text.clone() })
                .collect()
        } else {
            vec![]
        };
        PickDto { view: v, truth: Some(PickTruth { ok, call, missed }) }
    }
}

/// The picker for a receive-only source (a WAV file, a sound card): it finds rounds from gaps
/// on the band (the demo's operator has its own picker, which knows when we sent).
pub struct Receive {
    ears: Listener,
    pub picker: Picker,
}

impl Default for Receive {
    fn default() -> Self {
        let mut picker = Picker::new("", Rounds::Gap(1.6));
        picker.crowd = picker_rule();
        Self { ears: Listener::default(), picker }
    }
}

impl Receive {
    /// After every push to the engine.
    pub fn listen(&mut self, e: &mut Engine) {
        self.picker.theta = if e.mode == Mode::Single { Picker::THETA_SINGLE } else { Picker::THETA_PILEUP };
        self.picker.listen(self.ears.take(e, ""));
    }

    pub fn pick(&self, e: &Engine) -> PickDto {
        PickDto { view: self.picker.view(e.t()), truth: None }
    }
}

/// Builds the snapshots: remembers what was already sent (decoder frames per channel, closed
/// channels) and the CPU time at the last one.
#[derive(Default)]
pub struct Snapshots {
    sent: HashMap<u64, u64>,
    closed_sent: usize,
    cpu0: (f64, f64),
}

impl Snapshots {
    /// `pos`: (position, duration) in a file.
    pub fn take(&mut self, e: &mut Engine, pos: Option<(f64, f64)>, demo: Option<&DemoRun>, pick: Option<PickDto>) -> Snapshot {
        let wf = std::mem::take(&mut e.wf_rows)
            .into_iter()
            .map(|r| r.into_iter().map(|v| v.round().clamp(-200.0, 200.0) as i16).collect())
            .collect();
        let mut chans = vec![];
        for ch in &e.channels {
            let d = &ch.dec;
            let done = self.sent.entry(ch.id).or_insert(0);
            let new = ((d.spec_count - *done) as usize).min(d.spec_out.len());
            *done = d.spec_count;
            let spec = d.spec_out[d.spec_out.len() - new..]
                .iter()
                .flat_map(|r| r.iter().map(|&v| (v * 40.0).clamp(0.0, 255.0) as u8))
                .collect();
            let lines = ch.lines.iter().rev().take(30).rev().cloned().collect();
            chans.push(ChannelDto { id: ch.id, f: ch.f, pinned: ch.pinned, level_db: ch.level_db, resets: d.resets, lines, spec });
        }
        self.sent.retain(|id, _| e.channels.iter().any(|c| c.id == *id));
        let closed = e.closed[self.closed_sent..].to_vec();
        self.closed_sent = e.closed.len();
        let (t, cpu) = (e.t(), e.cpu_s);
        let load = if t > self.cpu0.0 { (cpu - self.cpu0.1) / (t - self.cpu0.0) } else { 0.0 };
        self.cpu0 = (t, cpu);
        Snapshot {
            t,
            mode: e.mode,
            load,
            wf,
            wf_df: FS as f64 / WF_FFT as f64,
            channels: chans,
            closed,
            pos: pos.map(|p| p.0),
            duration: pos.map(|p| p.1),
            demo: demo.map(|d| d.dto()),
            pick,
        }
    }
}
