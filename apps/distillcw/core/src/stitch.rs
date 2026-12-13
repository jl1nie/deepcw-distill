//! DeepCW's own reference decoder (deepcw-engine `examples/python/decode_morse.py`: `Decoder`,
//! `PosteriorStitcher`), for a full-window model (`model.onnx`, `model_narrow.onnx`): every
//! second the last <= 12 s of audio is decoded as one window, the windows' posteriors are
//! averaged with ramps at their edges, and characters are committed once they are 2 s
//! (the freeze guard) behind the newest audio. It is the baseline DistillCW is measured
//! against, so it is ported as it is: no confidence (each character is 1.0 unless
//! DISTILLCW_DEEPCW_CONF is set) and no reset.

use rustfft::{num_complex::Complex, Fft, FftPlanner};
use std::sync::Arc;

use crate::decoder::{CharEvent, Error, Model};

const NOISE_MIN_REL_PEAK: f32 = 1e-3;
const NOISE_MIN: f32 = 1e-5;
const MAX_SEGMENT_S: f64 = 12.0;
const MIN_PENDING_S: f64 = 2.0;
const STEP_S: f64 = 1.0;
const LEFT_CONTEXT_S: f64 = 4.0;
const FREEZE_GUARD_S: f64 = 2.0;
const LEFT_RAMP_S: f64 = 2.0;
const RIGHT_RAMP_S: f64 = 1.0;
const DILATION: usize = 1;
const WORD_BOUNDARY_BLANK_HOPS: usize = 134;
const MIN_VIEW_WEIGHT: f32 = 1e-3;
const UNCOVERED_LOG_PROB: f32 = -30.0;
const FFT: usize = 256;
const HOP: usize = 48;
const STRIDE: usize = 2;

#[derive(Clone, Copy, PartialEq)]
enum Prev {
    None,
    Char,
    Space,
}

struct Span {
    idx: usize,
    start: usize,
    end: usize,
}

pub struct Stitch {
    model: Arc<Model>,
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    bin0: usize,
    bins: usize,
    classes: usize,
    blank: usize,
    space: Option<usize>,
    fps: f64,
    left_ctx: usize,
    guard: usize,
    wb_frames: usize,
    audio: Vec<f32>,
    /// absolute sample index of audio[0]
    abase: usize,
    total: usize,
    next_end: usize,
    row_base: usize,
    sums: Vec<f32>,
    weights: Vec<f32>,
    covered_end: usize,
    frozen_end: usize,
    pub committed_end: usize,
    prev: Prev,
    blank_frames: usize,
    has_text: bool,
    with_conf: bool,
}

fn smoothstep(v: f64) -> f32 {
    let t = v.clamp(0.0, 1.0);
    (t * t * (3.0 - 2.0 * t)) as f32
}

fn log_softmax(r: &mut [f32]) {
    let peak = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let s: f32 = r.iter().map(|v| (v - peak).exp()).sum();
    let z = peak + s.ln();
    r.iter_mut().for_each(|v| *v -= z);
}

impl Stitch {
    pub fn new(model: Arc<Model>) -> Self {
        let m = &model.meta;
        let fs = crate::FS as f64;
        let bin_hz = fs / FFT as f64;
        let bin0 = (m.spectrogram_min_freq_hz / bin_hz).ceil() as usize;
        let bin1 = (m.spectrogram_max_freq_hz / bin_hz).floor() as usize + 1;
        let hop = (HOP * STRIDE) as f64;
        let space = m.chars.iter().position(|c| c == " ");
        Self {
            fft: FftPlanner::new().plan_fft_forward(FFT),
            window: (0..FFT).map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / FFT as f64).cos()) as f32).collect(),
            bin0,
            bins: bin1 - bin0,
            classes: m.num_classes.max(m.chars.len() + 1),
            blank: m.blank_index,
            space,
            fps: fs / hop,
            left_ctx: (LEFT_CONTEXT_S * fs / hop).round() as usize,
            guard: (FREEZE_GUARD_S * fs / hop).round() as usize,
            wb_frames: WORD_BOUNDARY_BLANK_HOPS.div_ceil(STRIDE),
            audio: vec![],
            abase: 0,
            total: 0,
            next_end: (MIN_PENDING_S * fs) as usize,
            row_base: 0,
            sums: vec![],
            weights: vec![],
            covered_end: 0,
            frozen_end: 0,
            committed_end: 0,
            prev: Prev::None,
            blank_frames: 0,
            has_text: false,
            with_conf: std::env::var("DISTILLCW_DEEPCW_CONF").is_ok_and(|v| v != "0"),
            model,
        }
    }

    fn context_start(&self) -> usize {
        self.frozen_end.saturating_sub(self.left_ctx)
    }

    /// Feed audio; committed characters go to `events` (frame = the span's last frame,
    /// 30 ms frames from the first sample). Returns the committed text.
    pub fn push(&mut self, x: &[f32], events: &mut Vec<CharEvent>, need_text: bool) -> Result<String, Error> {
        self.audio.extend_from_slice(x);
        self.total += x.len();
        let mut out = String::new();
        let step = (STEP_S * crate::FS as f64) as usize;
        while self.total >= self.next_end {
            let end = self.next_end;
            let max_seg = (MAX_SEGMENT_S * crate::FS as f64) as i64;
            let hop = (HOP * STRIDE) as i64;
            let ws = ((end as i64 - max_seg) as f64 / hop as f64).ceil().max(0.0) as usize;
            let start_frame = self.context_start().max(ws);
            out += &self.run_window(start_frame, end, events, need_text)?;
            self.next_end += step;
            // keep only what a later window can still read
            let keep_from = self.context_start() * HOP * STRIDE;
            if keep_from > self.abase {
                let d = (keep_from - self.abase).min(self.audio.len());
                self.audio.drain(..d);
                self.abase += d;
            }
        }
        Ok(out)
    }

    fn spectrogram(&mut self, a: &[f32]) -> (Vec<f32>, usize) {
        let pad = FFT / 2;
        let n = a.len();
        // np.pad(mode="reflect")
        let at = |i: i64| -> f32 {
            let j = i - pad as i64;
            let j = if j < 0 { -j } else if j >= n as i64 { 2 * (n as i64 - 1) - j } else { j };
            a[j.clamp(0, n as i64 - 1) as usize]
        };
        let frames = 1 + (n + 2 * pad - FFT) / HOP;
        let mut spec = vec![0.0f32; frames * self.bins];
        let mut buf = vec![Complex::new(0.0f32, 0.0); FFT];
        for f in 0..frames {
            for (k, c) in buf.iter_mut().enumerate() {
                *c = Complex::new(at((f * HOP + k) as i64) * self.window[k], 0.0);
            }
            self.fft.process(&mut buf);
            for b in 0..self.bins {
                spec[f * self.bins + b] = buf[self.bin0 + b].norm();
            }
        }
        let mut flat = spec.clone();
        flat.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let q = 0.9f64;
        let ray = (-2.0 * (1.0 - q).ln()).sqrt() as f32;
        let noise = (flat[(q * (flat.len() - 1) as f64).floor() as usize] / ray)
            .max(flat[flat.len() - 1] * NOISE_MIN_REL_PEAK)
            .max(NOISE_MIN);
        spec.iter_mut().for_each(|v| *v = (*v / noise).ln_1p());
        (spec, frames)
    }

    fn run_window(&mut self, start_frame: usize, end_sample: usize, events: &mut Vec<CharEvent>, need_text: bool) -> Result<String, Error> {
        let s0 = start_frame * HOP * STRIDE;
        let a: Vec<f32> = self.audio[s0 - self.abase..end_sample - self.abase].to_vec();
        if a.len() < FFT {
            return Ok(String::new());
        }
        let (spec, frames) = self.spectrogram(&a);
        let (lp, classes) = self.model.run_full(&spec, frames, self.bins)?;
        debug_assert_eq!(classes, self.classes);
        self.add_window(start_frame, &lp, classes);
        Ok(self.take(events, need_text))
    }

    fn add_window(&mut self, start: usize, logits: &[f32], c: usize) {
        let n = logits.len() / c;
        if n == 0 {
            return;
        }
        let end = start + n;
        let need = end - self.row_base;
        if self.weights.len() < need {
            self.sums.resize(need * c, 0.0);
            self.weights.resize(need, 0.0);
        }
        // to_dilated_log_probs
        let mut lp: Vec<f32> = logits.to_vec();
        lp.chunks_mut(c).for_each(log_softmax);
        let mut dil = vec![f32::NEG_INFINITY; n * c];
        for f in 0..n {
            for o in f.saturating_sub(DILATION)..(f + DILATION + 1).min(n) {
                for k in 0..c {
                    dil[f * c + k] = dil[f * c + k].max(lp[o * c + k]);
                }
            }
            dil[f * c + self.blank] = lp[f * c + self.blank];
        }
        dil.chunks_mut(c).for_each(log_softmax);
        let first = self.frozen_end.saturating_sub(start);
        for f in first..n {
            let left = if start == 0 { f64::INFINITY } else { f as f64 / self.fps };
            let right = (n - 1 - f) as f64 / self.fps;
            let w = (smoothstep(left / LEFT_RAMP_S) * smoothstep(right / RIGHT_RAMP_S)).max(MIN_VIEW_WEIGHT);
            let r = start + f - self.row_base;
            for k in 0..c {
                self.sums[r * c + k] += w * dil[f * c + k];
            }
            self.weights[r] += w;
        }
        self.covered_end = self.covered_end.max(end);
        self.frozen_end = self.frozen_end.max(end.saturating_sub(self.guard));
    }

    fn scores(&self, s: usize, e: usize) -> Vec<f32> {
        let c = self.classes;
        let mut out = vec![UNCOVERED_LOG_PROB; (e - s) * c];
        for f in s..e {
            let r = f - self.row_base;
            let w = self.weights[r];
            if w > 0.0 {
                for k in 0..c {
                    out[(f - s) * c + k] = self.sums[r * c + k] / w;
                }
            } else {
                out[(f - s) * c + self.blank] = 0.0;
            }
        }
        out
    }

    fn take(&mut self, events: &mut Vec<CharEvent>, need_text: bool) -> String {
        let start = self.committed_end;
        if self.covered_end <= start {
            return String::new();
        }
        let c = self.classes;
        let starts_word = !self.has_text || self.prev == Prev::Space;
        let scores = self.scores(start, self.covered_end);
        let n = scores.len() / c;
        let argmax: Vec<usize> = scores
            .chunks(c)
            .map(|r| {
                let mut i = 0;
                for (k, &v) in r.iter().enumerate() {
                    if v > r[i] {
                        i = k;
                    }
                }
                i
            })
            .collect();
        // decode_ctc_greedy
        let mut idx = argmax.clone();
        if let Some(sp) = self.space {
            // previous: -2 char, sp space, -1 none
            let mut previous: i64 = match self.prev {
                Prev::Char => -2,
                Prev::Space => sp as i64,
                Prev::None => -1,
            };
            let mut f = 0;
            while f < n {
                if idx[f] != self.blank {
                    previous = idx[f] as i64;
                    f += 1;
                    continue;
                }
                let rs = f;
                while f < n && idx[f] == self.blank {
                    f += 1;
                }
                let following: i64 = if f < n { idx[f] as i64 } else { -1 };
                let run = f - rs + if rs == 0 { self.blank_frames } else { 0 };
                if run >= self.wb_frames && previous != -1 && previous != sp as i64 && following >= 0 && following != sp as i64 {
                    idx[rs..f].iter_mut().for_each(|v| *v = sp);
                }
            }
        }
        let mut spans: Vec<Span> = vec![];
        let mut prev_i: i64 = -1;
        let mut active = false;
        for (f, &i) in idx.iter().enumerate() {
            if i == self.blank {
                prev_i = -1;
                active = false;
                continue;
            }
            if i as i64 == prev_i {
                if active {
                    spans.last_mut().unwrap().end = start + f;
                }
                continue;
            }
            prev_i = i as i64;
            if i >= self.model.meta.chars.len() {
                active = false;
                continue;
            }
            spans.push(Span { idx: i, start: start + f, end: start + f });
            active = true;
        }
        let is_space = |s: &Span| Some(s.idx) == self.space;
        let limit = self.frozen_end;
        let mut cc = 0;
        for (i, s) in spans.iter().enumerate() {
            if s.end + 1 >= limit {
                break;
            }
            if !is_space(s) {
                cc = i + 1;
            }
        }
        let mut text = String::new();
        if cc > 0 {
            // to_lane_text, with the decoder's leading space between commits
            let mut lead = starts_word;
            let mut pending = false;
            let mut first = true;
            for s in &spans[..cc] {
                if is_space(s) {
                    if first {
                        lead = true;
                    } else {
                        pending = true;
                    }
                    continue;
                }
                if (first && lead && self.has_text) || pending {
                    events.push(CharEvent { ch: " ".into(), frame: s.start as i64, prob: 1.0 });
                    if need_text {
                        text.push(' ');
                    }
                    pending = false;
                }
                first = false;
                let ch = &self.model.meta.chars[s.idx];
                let prob = if self.with_conf {
                    (s.start..=s.end).map(|f| scores[(f - start) * c + s.idx].exp()).fold(0.0f32, f32::max)
                } else {
                    1.0
                };
                events.push(CharEvent { ch: ch.clone(), frame: s.end as i64, prob });
                if need_text {
                    text += ch;
                }
            }
            self.has_text = true;
            self.committed_end = spans[cc - 1].end + 1;
            self.prev = Prev::Char;
            self.blank_frames = 0;
        }
        let next_char = spans[cc..].iter().find(|s| !is_space(s)).map(|s| s.start).unwrap_or(usize::MAX);
        let release_end = self.frozen_end.min(next_char) as i64 - 1;
        let (mut prev, mut blanks) = (self.prev, self.blank_frames);
        let mut f = self.committed_end as i64;
        while f < release_end {
            if Some(argmax[f as usize - start]) == self.space {
                prev = Prev::Space;
                blanks = 0;
            } else {
                blanks += 1;
            }
            f += 1;
        }
        if release_end > self.committed_end as i64 {
            self.prev = prev;
            self.blank_frames = blanks;
            self.committed_end = release_end as usize;
        }
        let drop = (self.committed_end - self.row_base).min(self.weights.len());
        if drop > 0 {
            self.sums.drain(..drop * c);
            self.weights.drain(..drop);
            self.row_base += drop;
        }
        text
    }
}
