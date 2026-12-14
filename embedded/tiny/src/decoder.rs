//! The streaming decoder around the model: what `distillcw_core::decoder::StreamingDecoder`
//! does, for one station.
//!
//! - Every `2·chunk` spectrogram frames (0.48 s) the model runs once. The input is
//!   `log1p(magnitude / noise)`; the noise is the 0.9 quantile of the past 6 s of magnitudes
//!   (400 frames, the new chunk included) over sqrt(−2 ln 0.1).
//! - Greedy CTC: a character when the best class is not the blank and differs from the last
//!   frame's; its confidence is the class's probability at that frame.
//! - With look-ahead, the first step's output is dropped.
//! - After `reset_after_s` with no character the model state is cleared and the last
//!   `replay_chunks` chunks (2) are run again (a causal model stops decoding after a long
//!   stretch of noise).
//! - With `onset` set, the state is also cleared when a transmission starts in the channel
//!   (energy at 800 Hz after a quiet stretch), and the chunk before it and the chunk with it
//!   are run again: the model then starts each transmission from noise, as in training,
//!   instead of carrying the state of the last one or being reset in the middle of it.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use libm::log1pf;

use crate::model::{Model, State};
use crate::spec::{BINS, Frames};
use crate::{BLANK, CHARS, FRAME_S, FS, N42};

const RAYLEIGH: f32 = 2.145_966; // sqrt(-2 ln 0.1)
const NOISE_FRAMES: usize = 400; // 6 s of 15 ms frames
/// chunks run again at an onset reset: the one before the onset (the pre-roll) and its own
const ONSET_REPLAY: usize = 2;
/// spectrogram rows (12.5 Hz bins from 400 Hz) of the channel's centre, 775-825 Hz
const CENTRE: core::ops::Range<usize> = 30..35;

/// The onset detector: a transmission starts when the energy at the channel's centre stays
/// `ratio` times above its floor (the 0.2 quantile of the last `floor_s`) for `min_rows`
/// spectrogram rows (15 ms each) after at least `quiet_s` without such energy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Onset {
    pub ratio: f32,
    pub min_rows: usize,
    pub quiet_s: f64,
    pub floor_s: f64,
}

impl Default for Onset {
    fn default() -> Self {
        Self { ratio: 8.0, min_rows: 3, quiet_s: 1.5, floor_s: 4.0 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Char {
    /// ASCII; b' ' is a word gap
    pub ch: u8,
    /// output frame (30 ms) counted from the first sample pushed
    pub frame: i64,
    pub prob: f32,
}

impl Char {
    pub fn time_s(&self) -> f64 {
        self.frame as f64 * FRAME_S
    }
}

pub struct Decoder<'a> {
    model: &'a Model<'a>,
    state: State,
    frames: Frames,
    raw: Vec<[f32; BINS]>,
    /// the last NOISE_FRAMES frames as f32 bit patterns, a ring (allocated at the first step)
    hist: Vec<u32>,
    hpos: usize,
    hlen: usize,
    recent: VecDeque<Vec<[f32; BINS]>>,
    prev: i32,
    skip: usize,
    idle_frames: usize,
    pub reset_after_s: Option<f64>,
    /// chunks run again after an idle reset
    pub replay_chunks: usize,
    /// reset at the start of each transmission (off unless set to `Some`)
    pub onset: Option<Onset>,
    /// centre energy of the recent rows, for the onset floor
    centre: VecDeque<f32>,
    rows_quiet: usize,
    run_rows: usize,
    quiet_before_run: usize,
    pub onsets: usize,
    /// the noise estimate stands still (our own transmitter is on and the receiver muted:
    /// its silence would drag the estimate down)
    pub hold_noise: bool,
    pub text: String,
    /// every character emitted, in order (take them with `core::mem::take`)
    pub chars: Vec<Char>,
    pub frames_out: i64,
    pub resets: usize,
    /// every output row (42 log-probs) emitted, for tests; off unless set to `Some`
    pub record_logp: Option<Vec<f32>>,
    /// every spectrogram frame (65 magnitudes, 400-1200 Hz), for a waterfall; off unless
    /// set to `Some` (the caller drains it)
    pub record_rows: Option<Vec<[f32; BINS]>>,
    /// the noise level of the last step (the spectrogram is divided by it)
    pub noise_level: f32,
    out: Vec<f32>,
}

impl<'a> Decoder<'a> {
    pub fn new(model: &'a Model<'a>, reset_after_s: Option<f64>) -> Self {
        Self {
            state: model.new_state(),
            frames: Frames::new(),
            raw: Vec::with_capacity(model.input_frames()),
            hist: Vec::new(),
            hpos: 0,
            hlen: 0,
            recent: VecDeque::with_capacity(ONSET_REPLAY + 1),
            prev: -1,
            skip: model.cfg.lookahead_chunks,
            idle_frames: 0,
            reset_after_s,
            replay_chunks: 2,
            onset: None,
            centre: VecDeque::new(),
            rows_quiet: 0,
            run_rows: 0,
            quiet_before_run: 0,
            onsets: 0,
            hold_noise: false,
            text: String::new(),
            chars: Vec::new(),
            frames_out: 0,
            resets: 0,
            record_logp: None,
            record_rows: None,
            noise_level: 1.0,
            out: vec![0.0; model.cfg.chunk * N42],
            model,
        }
    }

    /// Model state, in floats (memory budget).
    pub fn state_floats(&self) -> usize {
        self.state.floats()
    }

    /// Feed audio at 3200 Hz; returns how many characters were added to `chars`.
    pub fn push(&mut self, x: &[f32]) -> usize {
        let before = self.chars.len();
        let mut rows = Vec::new();
        self.frames.push(x, |row| rows.push(*row));
        for row in rows {
            if let Some(r) = &mut self.record_rows {
                r.push(row);
            }
            self.raw.push(row);
            if self.raw.len() == self.model.input_frames() {
                self.step();
            }
        }
        self.chars.len() - before
    }

    /// Push 1.5 s of silence so the last chunk (and its look-ahead) runs.
    pub fn flush(&mut self) -> usize {
        self.push(&vec![0.0; FS * 3 / 2])
    }

    fn step(&mut self) {
        let raw = core::mem::take(&mut self.raw);
        if self.hist.is_empty() {
            self.hist = vec![0; NOISE_FRAMES * BINS];
        }
        for r in raw.iter().filter(|_| !self.hold_noise) {
            for (h, v) in self.hist[self.hpos * BINS..(self.hpos + 1) * BINS].iter_mut().zip(r) {
                *h = v.to_bits();
            }
            self.hpos = (self.hpos + 1) % NOISE_FRAMES;
            self.hlen = (self.hlen + 1).min(NOISE_FRAMES);
        }
        let onset = self.detect(&raw);
        let keep = self.replay_chunks.max(ONSET_REPLAY);
        if onset {
            self.recent.push_back(raw);
            while self.recent.len() > keep {
                self.recent.pop_front();
            }
            self.onset_reset();
        } else {
            self.run(&raw);
            self.recent.push_back(raw);
            while self.recent.len() > keep {
                self.recent.pop_front();
            }
            if self.reset_after_s.is_some_and(|t| self.idle_frames as f64 * FRAME_S > t) {
                self.reset();
            }
        }
        self.raw = Vec::with_capacity(self.model.input_frames());
    }

    /// True if a transmission starts in this chunk (always false without `onset`).
    fn detect(&mut self, raw: &[[f32; BINS]]) -> bool {
        let Some(o) = self.onset else { return false };
        let rows_s = 1.0 / (FRAME_S / 2.0); // spectrogram rows per second
        let floor = if self.centre.len() as f64 >= rows_s {
            let mut v: Vec<f32> = self.centre.iter().copied().collect();
            let k = (0.2 * (v.len() - 1) as f64) as usize;
            let (_, f, _) = v.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
            Some((*f).max(1e-20))
        } else {
            None
        };
        let quiet = (o.quiet_s * rows_s) as usize;
        let cap = (o.floor_s * rows_s) as usize;
        let mut hit = false;
        for r in raw {
            let e: f32 = r[CENTRE].iter().map(|v| v * v).sum();
            if floor.is_some_and(|f| e > o.ratio * f) {
                if self.run_rows == 0 {
                    self.quiet_before_run = self.rows_quiet;
                }
                self.run_rows += 1;
                if self.run_rows >= o.min_rows {
                    // a run shorter than min_rows (a noise spike) still counts as quiet
                    self.rows_quiet = 0;
                    if self.run_rows == o.min_rows && self.quiet_before_run >= quiet {
                        hit = true;
                    }
                } else {
                    self.rows_quiet += 1;
                }
            } else {
                self.run_rows = 0;
                self.rows_quiet += 1;
            }
            self.centre.push_back(e);
            while self.centre.len() > cap {
                self.centre.pop_front();
            }
        }
        hit
    }

    /// Fresh state at the start of a transmission: run the chunk before it and its own chunk
    /// (not yet run) again. Their output frames follow the ones already emitted.
    fn onset_reset(&mut self) {
        self.onsets += 1;
        self.state.clear();
        let la = self.model.cfg.lookahead_chunks;
        self.skip = la;
        self.prev = -1;
        self.idle_frames = 0;
        let n = self.recent.len().min(ONSET_REPLAY);
        self.frames_out -= (n as i64 - 1 - la as i64) * self.model.cfg.chunk as i64;
        let recent: Vec<_> = self.recent.iter().skip(self.recent.len() - n).cloned().collect();
        for raw in &recent {
            self.run(raw);
        }
    }

    fn noise(&mut self) -> f32 {
        // magnitudes are >= 0, so their bit patterns sort as the values do: the 90% point
        // by a radix select on the bits (no copy, no sort), the same element as sorting
        let vals = &self.hist[..self.hlen * BINS];
        let n = vals.len();
        let mut k = (0.9 * (n - 1) as f64) as usize;
        let max = f32::from_bits(vals.iter().copied().max().unwrap_or(0));
        let (mut prefix, mut mask) = (0u32, 0u32);
        let mut counts = [0u32; 2048];
        for (shift, nb) in [(21u32, 11u32), (10, 11), (0, 10)] {
            let m = (1u32 << nb) - 1;
            counts[..=m as usize].fill(0);
            for &v in vals {
                if v & mask == prefix {
                    counts[((v >> shift) & m) as usize] += 1;
                }
            }
            for (b, &c) in counts[..=m as usize].iter().enumerate() {
                if k < c as usize {
                    prefix |= (b as u32) << shift;
                    mask |= m << shift;
                    break;
                }
                k -= c as usize;
            }
        }
        let a = f32::from_bits(prefix) / RAYLEIGH;
        let b = if a > max * 1e-3 { a } else { max * 1e-3 };
        if b > 1e-5 { b } else { 1e-5 }
    }

    fn run(&mut self, raw: &[[f32; BINS]]) {
        let tn = crate::prof::now();
        let noise = self.noise();
        self.noise_level = noise;
        let spec: Vec<f32> = raw.iter().flat_map(|r| r.iter().map(move |v| log1pf(v / noise))).collect();
        crate::prof::add(crate::prof::Part::Noise, tn);
        let mut out = core::mem::take(&mut self.out);
        self.model.step(&spec, &mut self.state, &mut out);
        let te = crate::prof::now();
        if self.skip > 0 {
            self.skip -= 1;
        } else {
            let emitted = self.emit(&out);
            let rows = out.len() / N42;
            self.idle_frames = if emitted { 0 } else { self.idle_frames + rows };
        }
        self.out = out;
        crate::prof::add(crate::prof::Part::Emit, te);
    }

    /// Greedy CTC over one step's rows; true if a character other than the space came out.
    fn emit(&mut self, lp: &[f32]) -> bool {
        let mut any = false;
        for (k, row) in lp.chunks(N42).enumerate() {
            if let Some(rec) = &mut self.record_logp {
                rec.extend_from_slice(row);
            }
            let mut i = 0;
            for (j, &v) in row.iter().enumerate() {
                if v > row[i] {
                    i = j;
                }
            }
            if i as i32 != self.prev && i != BLANK {
                let ch = CHARS[i];
                self.text.push(ch as char);
                self.chars.push(Char { ch, frame: self.frames_out + k as i64, prob: crate::ops::exp(row[i]) });
                any |= ch != b' ';
            }
            self.prev = i as i32;
        }
        self.frames_out += (lp.len() / N42) as i64;
        any
    }

    /// The model.
    pub fn model(&self) -> &'a Model<'a> {
        self.model
    }

    /// Start over as a new decoder would (a new station), keeping the allocations.
    pub fn restart(&mut self) {
        self.fresh();
        self.hpos = 0;
        self.hlen = 0;
        self.noise_level = 1.0;
    }

    /// The noise estimate has at least 2 s behind it.
    pub fn noise_ready(&self) -> bool {
        self.hlen as f64 * FRAME_S / 2.0 >= 2.0
    }

    /// Start over as `restart` does, but keep the noise estimate: a new station on the same
    /// band and filter, right after our own transmission (`Single::set_tx`). The few seconds
    /// heard since are mostly that station's keying, and in a 50 Hz channel their 90% point
    /// would be the signal, not the noise.
    pub fn fresh(&mut self) {
        self.state.clear();
        self.frames = Frames::new();
        self.raw.clear();
        self.recent.clear();
        self.centre.clear();
        self.rows_quiet = 0;
        self.run_rows = 0;
        self.quiet_before_run = 0;
        self.prev = -1;
        self.skip = self.model.cfg.lookahead_chunks;
        self.idle_frames = 0;
        self.text.clear();
        self.chars.clear();
        self.frames_out = 0;
    }

    /// Run `chunks` chunks of silence (the muted receiver) through a fresh state, so it starts
    /// from a quiet input as in training. After our own transmission a caller who began during
    /// the break-in delay is first heard from the middle of a character, and a state started
    /// there can stay silent for good. Nothing goes into the noise estimate.
    pub fn quiet_lead(&mut self, chunks: usize) {
        let la = self.model.cfg.lookahead_chunks;
        self.frames_out -= (chunks as i64 - la as i64) * self.model.cfg.chunk as i64;
        let quiet = vec![[0.0f32; BINS]; self.model.input_frames()];
        for _ in 0..chunks {
            self.run(&quiet);
        }
    }

    /// Fresh model state, then the last chunks again (their frames are rewound so
    /// `frames_out` stays aligned with the audio). The noise estimate is kept.
    pub fn reset(&mut self) {
        self.resets += 1;
        self.state.clear();
        let la = self.model.cfg.lookahead_chunks;
        self.skip = la;
        self.prev = -1;
        self.idle_frames = 0;
        let n = self.recent.len().min(self.replay_chunks);
        self.frames_out -= (n as i64 - la as i64) * self.model.cfg.chunk as i64;
        let recent: Vec<_> = self.recent.iter().skip(self.recent.len() - n).cloned().collect();
        for raw in &recent {
            self.run(raw);
        }
    }

    /// The text with runs of spaces collapsed.
    pub fn result(&self) -> String {
        let mut s = String::new();
        for w in self.text.split_whitespace() {
            if !s.is_empty() {
                s.push(' ');
            }
            s.push_str(w);
        }
        s
    }
}

