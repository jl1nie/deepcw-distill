//! The streaming decoder around the model: what `distillcw_core::decoder::StreamingDecoder`
//! does, for one station.
//!
//! - Every `2·chunk` spectrogram frames (0.48 s) the model runs once. The input is
//!   `log1p(magnitude / noise)`; the noise is the 0.9 quantile of the past 6 s of magnitudes
//!   (400 frames, the new chunk included) over sqrt(−2 ln 0.1).
//! - Greedy CTC: a character when the best class is not the blank and differs from the last
//!   frame's; its confidence is the class's probability at that frame.
//! - With look-ahead, the first step's output is dropped.
//! - After `reset_after_s` with no character the model state is cleared and the last 2
//!   chunks are run again (a causal model stops decoding after a long stretch of noise).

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
const REPLAY_CHUNKS: usize = 2;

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
            recent: VecDeque::with_capacity(REPLAY_CHUNKS + 1),
            prev: -1,
            skip: model.cfg.lookahead_chunks,
            idle_frames: 0,
            reset_after_s,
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
        for r in raw.iter() {
            for (h, v) in self.hist[self.hpos * BINS..(self.hpos + 1) * BINS].iter_mut().zip(r) {
                *h = v.to_bits();
            }
            self.hpos = (self.hpos + 1) % NOISE_FRAMES;
            self.hlen = (self.hlen + 1).min(NOISE_FRAMES);
        }
        self.run(&raw);
        self.recent.push_back(raw);
        while self.recent.len() > REPLAY_CHUNKS {
            self.recent.pop_front();
        }
        self.raw = Vec::with_capacity(self.model.input_frames());
        if self.reset_after_s.is_some_and(|t| self.idle_frames as f64 * FRAME_S > t) {
            self.reset();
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
        self.state.clear();
        self.frames = Frames::new();
        self.raw.clear();
        self.hpos = 0;
        self.hlen = 0;
        self.recent.clear();
        self.prev = -1;
        self.skip = self.model.cfg.lookahead_chunks;
        self.idle_frames = 0;
        self.text.clear();
        self.chars.clear();
        self.frames_out = 0;
        self.noise_level = 1.0;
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
        self.frames_out -= (self.recent.len() as i64 - la as i64) * self.model.cfg.chunk as i64;
        let recent: Vec<_> = self.recent.iter().cloned().collect();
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

