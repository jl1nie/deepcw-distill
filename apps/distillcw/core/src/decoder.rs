//! Streaming decoder for a `*_stream.onnx` student (port of `scripts/stream_decode.py`).
//!
//! Audio (3200 Hz) becomes STFT frames as it arrives (hop 48, FFT 256, periodic Hann, bins
//! 32..97 = 400-1200 Hz). The noise level is the 90th percentile of the last 6 s of frames
//! over the Rayleigh factor; the model sees log1p(|X| / noise). Every `chunk_input_frames`
//! frames one model step runs with explicit state tensors, and the CTC output is collapsed
//! greedily. After `reset_after_s` of output with no character the state is zeroed and the
//! last chunks are replayed (a long stretch of noise otherwise drives the causal model into a
//! state where it stops decoding).

use std::path::Path;
use std::sync::Arc;

use rustfft::{num_complex::Complex, Fft, FftPlanner};
use serde::Deserialize;

pub const FFT: usize = 256;
pub const HOP: usize = 48;
pub const BIN0: usize = 32;
pub const BIN1: usize = 97;
pub const BINS: usize = BIN1 - BIN0;

#[derive(Debug, Clone, Deserialize)]
pub struct Meta {
    pub chars: Vec<String>,
    pub blank_index: usize,
    // streaming models (`*_stream.onnx`); a full-window model (DeepCW's own) has none of these
    #[serde(default)]
    pub chunk_input_frames: usize,
    #[serde(default)]
    pub chunk_encoder_frames: usize,
    #[serde(default)]
    pub state_names: Vec<String>,
    #[serde(default)]
    pub state_shapes: std::collections::HashMap<String, Vec<usize>>,
    #[serde(default)]
    pub lookahead_chunks: usize,
    #[serde(default)]
    pub left_context_frames: usize,
    // full-window models (deepcw-engine's model.onnx / model_narrow.onnx)
    #[serde(default)]
    pub num_classes: usize,
    #[serde(default = "default_lo")]
    pub spectrogram_min_freq_hz: f64,
    #[serde(default = "default_hi")]
    pub spectrogram_max_freq_hz: f64,
    /// stacked context (s) given by the model itself (a .dcwt blob has no state tensors)
    #[serde(skip)]
    pub stacked_s: Option<f64>,
}

fn default_lo() -> f64 {
    400.0
}
fn default_hi() -> f64 {
    1200.0
}

impl Meta {
    /// A full-window model, decoded with DeepCW's own stitcher (`stitch.rs`).
    pub fn full_window(&self) -> bool {
        self.chunk_input_frames == 0
    }

    /// How far back (s) an output can depend on, as `distillcw-tiny`'s
    /// `Config::stacked_context_s`: every layer adds its attention's past (the cached keys plus
    /// its own chunk) and its depthwise conv's history (the `cv` states).
    pub fn stacked_context_s(&self) -> f64 {
        if let Some(s) = self.stacked_s {
            return s;
        }
        let frames: usize = self.state_names.iter().filter(|n| n.starts_with("cv"))
            .map(|n| self.state_shapes[n][2] + self.left_context_frames + self.chunk_encoder_frames)
            .sum();
        frames as f64 * 0.03
    }

    /// Whether the idle reset is needed: only when the stacked context outlives the 12 s
    /// training clips (`training.md`, section 3). A full-window model never carries state.
    pub fn needs_idle_reset(&self) -> bool {
        !self.full_window() && self.stacked_context_s() > 12.0
    }
}

/// A loaded model, shared by every channel (each channel keeps its own state).
pub struct Model {
    backend: Backend,
    pub meta: Meta,
}

enum Backend {
    #[cfg(feature = "ort")]
    Ort { session: std::sync::Mutex<ort::session::Session>, out_names: Vec<String> },
    /// distillcw-tiny in float32 (no int8): the same network as the ONNX, in pure Rust
    #[cfg(feature = "tiny")]
    Tiny(distillcw_tiny::model::Model<'static>),
}

/// One channel's model state.
#[derive(Clone)]
pub enum State {
    /// the ONNX's state tensors, in `Meta::state_names` order
    Tensors(Vec<Vec<f32>>),
    #[cfg(feature = "tiny")]
    Tiny(Box<distillcw_tiny::model::State>),
}

impl State {
    fn clear(&mut self) {
        match self {
            State::Tensors(t) => t.iter_mut().for_each(|s| s.fill(0.0)),
            #[cfg(feature = "tiny")]
            State::Tiny(s) => s.clear(),
        }
    }
}

pub type Error = Box<dyn std::error::Error + Send + Sync>;

impl Model {
    /// `path` is the `*_stream.onnx` (its metadata is `path` + ".json") or a `.dcwt` blob.
    pub fn load(path: impl AsRef<Path>) -> Result<Arc<Self>, Error> {
        Self::load_as(path, true)
    }

    /// As [`Model::load`], a `.dcwt` in int8 ([`Model::from_dcwt_int8`]) unless `float`.
    pub fn load_as(path: impl AsRef<Path>, float: bool) -> Result<Arc<Self>, Error> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if path.extension().is_some_and(|x| x == "dcwt") {
            return if float { Self::from_dcwt(&bytes) } else { Self::from_dcwt_int8(&bytes) };
        }
        let meta = std::fs::read(format!("{}.json", path.display()))?;
        Self::from_memory(&bytes, &meta)
    }

    /// A model held in memory (e.g. built into the program with include_bytes!).
    #[cfg(feature = "ort")]
    pub fn from_memory(onnx: &[u8], meta_json: &[u8]) -> Result<Arc<Self>, Error> {
        use ort::session::Session;
        let meta: Meta = serde_json::from_slice(meta_json)?;
        // one ONNX Runtime environment per process, shared by every model loaded
        static ENV: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();
        let env = match ENV.get() {
            Some(e) => e,
            None => {
                let e = ort::init().with_name("deepcw").build()?;
                ENV.get_or_init(|| e)
            }
        };
        // builder errors carry the (non-Send) builder: pass them on as text
        let session = Session::builder(env)?
            .with_intra_threads(1)
            .map_err(|e| -> Error { e.to_string().into() })?
            .commit_from_memory(onnx)?;
        let out_names = session.outputs().iter().map(|o| o.name().to_string()).collect();
        Ok(Arc::new(Self { backend: Backend::Ort { session: std::sync::Mutex::new(session), out_names }, meta }))
    }

    #[cfg(not(feature = "ort"))]
    pub fn from_memory(_onnx: &[u8], _meta_json: &[u8]) -> Result<Arc<Self>, Error> {
        Err("this build has no ONNX Runtime: give a .dcwt model".into())
    }

    /// A `.dcwt` blob (`scripts/export_tiny.py`), run by distillcw-tiny in float32. The model
    /// lives as long as the program (its weights are read in place from a copy kept for good).
    #[cfg(feature = "tiny")]
    pub fn from_dcwt(blob: &[u8]) -> Result<Arc<Self>, Error> {
        Self::dcwt(blob, false)
    }

    /// As [`Model::from_dcwt`], with every weight and the attention in int8, as the CoreS3 runs
    /// it: twice as fast on a PC. H0b copies synthetic CW alike down to -12 dB; on five minutes of
    /// the synthetic ALL JA band the contest skimmer spotted the same runners, one caller fewer
    /// and one bust more of 376 spots (`docs/en/results.md`).
    #[cfg(feature = "tiny")]
    pub fn from_dcwt_int8(blob: &[u8]) -> Result<Arc<Self>, Error> {
        Self::dcwt(blob, true)
    }

    #[cfg(feature = "tiny")]
    fn dcwt(blob: &[u8], int8: bool) -> Result<Arc<Self>, Error> {
        use distillcw_tiny::{blob::Blob, CHARS, BLANK, N42};
        // a 16-aligned copy that is never freed
        let words: &'static mut [u128] = Box::leak(vec![0u128; blob.len().div_ceil(16)].into_boxed_slice());
        // SAFETY: words holds at least blob.len() bytes, and u8 has no alignment
        let bytes: &'static [u8] = unsafe {
            std::ptr::copy_nonoverlapping(blob.as_ptr(), words.as_mut_ptr() as *mut u8, blob.len());
            std::slice::from_raw_parts(words.as_ptr() as *const u8, blob.len())
        };
        let b = Blob::parse(bytes).map_err(|e| format!("dcwt: {e:?}"))?;
        let mut m = distillcw_tiny::model::Model::new(&b).map_err(|e| format!("dcwt: {e:?}"))?;
        if int8 {
            crate::simd::install();
            m.quantize(distillcw_tiny::model::Quant::All);
            m.quantize_attention();
        }
        let c = m.cfg;
        if c.freq_bins != BINS {
            return Err(format!("dcwt: {} frequency bins, not {BINS}", c.freq_bins).into());
        }
        let meta = Meta {
            chars: CHARS.iter().map(|&b| (b as char).to_string()).collect(),
            blank_index: BLANK,
            chunk_input_frames: m.input_frames(),
            chunk_encoder_frames: c.chunk,
            state_names: vec![],
            state_shapes: Default::default(),
            lookahead_chunks: c.lookahead_chunks,
            left_context_frames: c.left_chunks * c.chunk,
            num_classes: N42,
            spectrogram_min_freq_hz: default_lo(),
            spectrogram_max_freq_hz: default_hi(),
            stacked_s: Some(c.stacked_context_s()),
        };
        Ok(Arc::new(Self { backend: Backend::Tiny(m), meta }))
    }

    #[cfg(not(feature = "tiny"))]
    pub fn from_dcwt(_blob: &[u8]) -> Result<Arc<Self>, Error> {
        Err("this build has no distillcw-tiny backend: give a *_stream.onnx model".into())
    }

    #[cfg(not(feature = "tiny"))]
    pub fn from_dcwt_int8(_blob: &[u8]) -> Result<Arc<Self>, Error> {
        Self::from_dcwt(_blob)
    }

    /// A fresh (zero) state for one channel.
    pub fn new_state(&self) -> State {
        match &self.backend {
            #[cfg(feature = "ort")]
            Backend::Ort { .. } => {
                let m = &self.meta;
                State::Tensors(m.state_names.iter().map(|n| vec![0.0f32; m.state_shapes[n].iter().product()]).collect())
            }
            #[cfg(feature = "tiny")]
            Backend::Tiny(t) => State::Tiny(Box::new(t.new_state())),
        }
    }

    /// A full-window model on one window: spectrogram [frames × bins]; returns log-probs.
    pub fn run_full(&self, spec: &[f32], frames: usize, bins: usize) -> Result<(Vec<f32>, usize), Error> {
        match &self.backend {
            #[cfg(feature = "ort")]
            Backend::Ort { session, .. } => {
                use ort::value::Tensor;
                let inputs = ort::inputs!["spectrogram" => Tensor::from_array(([1usize, 1, frames, bins], spec.to_vec()))?];
                let mut sess = session.lock().unwrap();
                let out = sess.run(inputs)?;
                let (shape, lp) = out["log_probs"].try_extract_tensor::<f32>()?;
                Ok((lp.to_vec(), shape[2] as usize))
            }
            #[cfg(feature = "tiny")]
            Backend::Tiny(_) => {
                let _ = (spec, frames, bins);
                Err("a .dcwt model is a streaming one".into())
            }
        }
    }

    /// One step: spectrogram [chunk_input_frames × 65] and the state (updated in place);
    /// returns log-probs [frames × classes] (row-major).
    fn run(&self, spec: &[f32], state: &mut State) -> Result<(Vec<f32>, usize), Error> {
        match (&self.backend, state) {
            #[cfg(feature = "ort")]
            (Backend::Ort { session, out_names }, State::Tensors(state)) => {
                use ort::value::Tensor;
                let m = &self.meta;
                let mut inputs = ort::inputs!["spectrogram" => Tensor::from_array(([1usize, 1, m.chunk_input_frames, BINS], spec.to_vec()))?];
                for (name, s) in m.state_names.iter().zip(state.iter()) {
                    let shape = m.state_shapes[name].clone();
                    inputs.push((format!("in_{name}").into(), Tensor::from_array((shape, s.clone()))?.into()));
                }
                let mut sess = session.lock().unwrap();
                let out = sess.run(inputs)?;
                let (shape, lp) = out["log_probs"].try_extract_tensor::<f32>()?;
                let classes = shape[2] as usize;
                let lp = lp.to_vec();
                for (name, s) in m.state_names.iter().zip(state.iter_mut()) {
                    let key = format!("out_{name}");
                    debug_assert!(out_names.contains(&key));
                    s.copy_from_slice(out[key.as_str()].try_extract_tensor::<f32>()?.1);
                }
                Ok((lp, classes))
            }
            #[cfg(feature = "tiny")]
            (Backend::Tiny(t), State::Tiny(st)) => {
                let mut out = vec![0.0f32; t.cfg.chunk * distillcw_tiny::N42];
                t.step(spec, st, &mut out);
                Ok((out, distillcw_tiny::N42))
            }
            #[allow(unreachable_patterns)]
            _ => Err("model state of another backend".into()),
        }
    }
}

pub struct StreamingDecoder {
    model: Arc<Model>,
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    state: State,
    buf: Vec<f32>,
    off: i64,
    next_frame: i64,
    raw: Vec<[f32; BINS]>,
    hist: std::collections::VecDeque<[f32; BINS]>,
    hist_len: usize,
    /// the noise estimate's copy of `hist` (kept for its allocation)
    noise_buf: std::cell::RefCell<Vec<f32>>,
    recent: std::collections::VecDeque<Vec<[f32; BINS]>>,
    replay_chunks: usize,
    prev: i64,
    skip: usize,
    pub reset_after_s: Option<f64>,
    idle_frames: usize,
    replaying: bool,
    pub text: String,
    pub frames_out: i64,
    pub resets: usize,
    /// decoder input frames (log1p(|X| / noise)), for displays; replays are not added
    pub spec_out: Vec<[f32; BINS]>,
    /// frames ever added to spec_out (it may be trimmed by the owner)
    pub spec_count: u64,
    /// every model output row (log-probs), for tests; off unless enabled
    pub record_logp: Option<Vec<Vec<f32>>>,
    /// every emitted character with its output frame and probability; off unless enabled
    pub events: Option<Vec<CharEvent>>,
    /// confidence (percent) of every character emitted, in order; the engine takes it
    pub conf_out: Vec<u8>,
    /// DeepCW's own decoder, for a full-window model
    stitch: Option<crate::stitch::Stitch>,
}

#[derive(Debug, Clone)]
pub struct CharEvent {
    pub ch: String,
    /// output frame (30 ms each) counted from the first audio sample pushed
    pub frame: i64,
    pub prob: f32,
}

const RAYLEIGH: f32 = 2.145_966; // sqrt(-2 ln 0.1)

/// DISTILLCW_NOISE_TRACE=label: each chunk's noise level on stderr (debugging).
fn noise_trace() -> Option<String> {
    static G: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    G.get_or_init(|| std::env::var("DISTILLCW_NOISE_TRACE").ok()).clone()
}
/// A frame with every bin under this (|X|; full-scale tone ~64) is digital silence.
const SILENT: f32 = 1e-6;

impl StreamingDecoder {
    pub fn new(model: Arc<Model>, reset_after_s: Option<f64>) -> Self {
        let m = &model.meta;
        let state = model.new_state();
        let skip = m.lookahead_chunks;
        // np.hanning(FFT + 1)[:-1]
        let window = (0..FFT)
            .map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / FFT as f64).cos()) as f32)
            .collect();
        Self {
            fft: FftPlanner::new().plan_fft_forward(FFT),
            window,
            state,
            buf: vec![0.0; FFT / 2],
            off: -(FFT as i64) / 2,
            next_frame: 0,
            raw: vec![],
            hist: Default::default(),
            hist_len: (6.0 * crate::FS as f64 / HOP as f64) as usize,
            noise_buf: Default::default(),
            recent: Default::default(),
            replay_chunks: 2,
            prev: -1,
            skip,
            reset_after_s,
            idle_frames: 0,
            replaying: false,
            text: String::new(),
            frames_out: 0,
            resets: 0,
            spec_out: vec![],
            spec_count: 0,
            record_logp: None,
            events: None,
            conf_out: vec![],
            stitch: m.full_window().then(|| crate::stitch::Stitch::new(model.clone())),
            model,
        }
    }

    pub fn meta(&self) -> &Meta {
        &self.model.meta
    }

    fn noise(&self) -> f32 {
        if self.hist.is_empty() {
            return 1e-5; // nothing but digital silence yet
        }
        let mut flat = self.noise_buf.borrow_mut();
        flat.clear();
        for r in &self.hist {
            flat.extend_from_slice(&r[..]);
        }
        let i = (0.9 * (flat.len() - 1) as f64).floor() as usize;
        // the value a full sort would put at i, and the largest (a sort took a tenth of the skimmer)
        let (_, &mut qi, above) = flat.select_nth_unstable_by(i, |a, b| a.partial_cmp(b).unwrap());
        let top = above.iter().copied().fold(qi, f32::max);
        let q = qi / RAYLEIGH;
        q.max(top * 1e-3).max(1e-5)
    }

    /// Feed audio (3200 Hz); returns newly decoded text.
    pub fn push(&mut self, samples: &[f32]) -> Result<String, Error> {
        if let Some(st) = &mut self.stitch {
            let mut ev = vec![];
            let s = st.push(samples, &mut ev, true)?;
            self.frames_out = st.committed_end as i64;
            for e in &ev {
                if e.ch != " " {
                    self.conf_out.push((e.prob * 100.0).round().clamp(0.0, 100.0) as u8);
                }
            }
            if let Some(evs) = &mut self.events {
                evs.extend(ev);
            }
            self.text += &s;
            return Ok(s);
        }
        self.buf.extend_from_slice(samples);
        let mut out = String::new();
        let mut spec = vec![Complex::new(0.0f32, 0.0); FFT];
        while self.next_frame * HOP as i64 + (FFT / 2) as i64 <= self.off + self.buf.len() as i64 {
            let st = (self.next_frame * HOP as i64 - (FFT / 2) as i64 - self.off) as usize;
            for (k, c) in spec.iter_mut().enumerate() {
                *c = Complex::new(self.buf[st + k] * self.window[k], 0.0);
            }
            self.fft.process(&mut spec);
            let mut row = [0.0f32; BINS];
            for (k, r) in row.iter_mut().enumerate() {
                *r = spec[BIN0 + k].norm();
            }
            self.raw.push(row);
            self.next_frame += 1;
            if self.raw.len() == self.model.meta.chunk_input_frames {
                out += &self.step()?;
            }
        }
        let drop = self.next_frame * HOP as i64 - (FFT / 2) as i64 - self.off;
        if drop > 0 {
            self.buf.drain(..drop as usize);
            self.off += drop;
        }
        Ok(out)
    }

    fn step(&mut self) -> Result<String, Error> {
        let raw = std::mem::take(&mut self.raw);
        // Digital silence at the start of a channel's history (a file that begins silent) never
        // enters the noise estimate. A receiver muted by our own transmission is the engine's
        // business (`Engine::step` fills it with the band's noise, in the audio).
        for r in raw.iter() {
            if !(self.hist.is_empty() && r.iter().all(|&v| v < SILENT)) {
                self.hist.push_back(*r);
            }
        }
        if let Some(tr) = &noise_trace() {
            eprintln!("{tr} noise {:.5} frames {}", self.noise(), self.next_frame);
        }
        while self.hist.len() > self.hist_len {
            self.hist.pop_front();
        }
        self.recent.push_back(raw.clone());
        while self.recent.len() > self.replay_chunks {
            self.recent.pop_front();
        }
        let out = self.run(&raw)?;
        if let Some(t) = self.reset_after_s {
            if self.idle_frames as f64 * 0.03 > t {
                self.reset()?;
            }
        }
        Ok(out)
    }

    fn run(&mut self, raw: &[[f32; BINS]]) -> Result<String, Error> {
        let noise = self.noise();
        let spec: Vec<[f32; BINS]> = raw.iter().map(|r| r.map(|v| (v / noise).ln_1p())).collect();
        if !self.replaying {
            self.spec_out.extend_from_slice(&spec);
            self.spec_count += spec.len() as u64;
        }
        let flat: Vec<f32> = spec.iter().flat_map(|r| r.iter().copied()).collect();
        let (lp, classes) = self.model.run(&flat, &mut self.state)?;
        if self.skip > 0 {
            self.skip -= 1;
            return Ok(String::new());
        }
        let s = self.emit(&lp, classes);
        let frames = lp.len() / classes;
        self.idle_frames = if s.trim().is_empty() { self.idle_frames + frames } else { 0 };
        Ok(s)
    }

    fn emit(&mut self, lp: &[f32], classes: usize) -> String {
        let m = &self.model.meta;
        let mut s = String::new();
        for (k, row) in lp.chunks(classes).enumerate() {
            if let Some(rec) = &mut self.record_logp {
                rec.push(row.to_vec());
            }
            // first maximum, as numpy's argmax
            let mut i = 0;
            for (k, &v) in row.iter().enumerate() {
                if v > row[i] {
                    i = k;
                }
            }
            let i = i as i64;
            if i != self.prev && i != m.blank_index as i64 {
                s += &m.chars[i as usize];
                self.conf_out.push((row[i as usize].exp() * 100.0).round().clamp(0.0, 100.0) as u8);
                if let Some(ev) = &mut self.events {
                    ev.push(CharEvent { ch: m.chars[i as usize].clone(), frame: self.frames_out + k as i64, prob: row[i as usize].exp() });
                }
            }
            self.prev = i;
        }
        self.frames_out += (lp.len() / classes) as i64;
        self.text += &s;
        s
    }

    /// Fresh model state, then replay the recent chunks (frames_out is rewound so it stays
    /// aligned with the audio). The noise estimate is kept.
    pub fn reset(&mut self) -> Result<(), Error> {
        if self.stitch.is_some() {
            return Ok(()); // DeepCW's decoder has no reset
        }
        self.resets += 1;
        let m = &self.model.meta;
        self.state.clear();
        self.skip = m.lookahead_chunks;
        self.prev = -1;
        self.idle_frames = 0;
        self.frames_out -= ((self.recent.len() as i64) - m.lookahead_chunks as i64) * m.chunk_encoder_frames as i64;
        self.replaying = true;
        let recent: Vec<_> = self.recent.iter().cloned().collect();
        for raw in recent {
            self.run(&raw)?;
        }
        self.replaying = false;
        Ok(())
    }

    /// What the decoder would put out if the audio from now on held no signal: the characters
    /// not yet put out, with their output frames. The input frames waiting for a chunk are
    /// completed, and the look-ahead chunk(s) made, from the quietest frames of the last 6 s
    /// (the channel's own noise, shaped by its filter), and run on a copy of the model's state;
    /// the decoder itself is unchanged. Once a station has stopped sending this gives his last
    /// characters a chunk or two (0.5-1 s) before the audio that follows would.
    pub fn peek(&self) -> Result<Vec<CharEvent>, Error> {
        let m = &self.model.meta;
        if self.stitch.is_some() || self.hist.is_empty() {
            return Ok(vec![]);
        }
        // the quietest third of the recent frames, in time order
        let mut energy: Vec<(f32, usize)> = self.hist.iter().enumerate().map(|(i, r)| (r.iter().sum::<f32>(), i)).collect();
        energy.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut quiet: Vec<usize> = energy[..energy.len().div_ceil(3)].iter().map(|x| x.1).collect();
        quiet.sort_unstable();
        let mut q = quiet.iter().cycle().map(|&i| self.hist[i]);
        let n = m.chunk_input_frames;
        let mut chunks: Vec<Vec<[f32; BINS]>> = vec![];
        if !self.raw.is_empty() {
            let mut c = self.raw.clone();
            c.extend(q.by_ref().take(n - c.len()));
            chunks.push(c);
        }
        for _ in 0..m.lookahead_chunks {
            chunks.push(q.by_ref().take(n).collect());
        }
        let noise = self.noise();
        let mut state = self.state.clone();
        let (mut skip, mut prev, mut frame) = (self.skip, self.prev, self.frames_out);
        let mut out = vec![];
        for raw in chunks {
            let flat: Vec<f32> = raw.iter().flat_map(|r| r.map(|v| (v / noise).ln_1p())).collect();
            let (lp, classes) = self.model.run(&flat, &mut state)?;
            if skip > 0 {
                skip -= 1;
                continue;
            }
            for row in lp.chunks(classes) {
                let mut i = 0;
                for (k, &v) in row.iter().enumerate() {
                    if v > row[i] {
                        i = k;
                    }
                }
                let i = i as i64;
                if i != prev && i != m.blank_index as i64 {
                    out.push(CharEvent { ch: m.chars[i as usize].clone(), frame, prob: row[i as usize].exp() });
                }
                prev = i;
                frame += 1;
            }
        }
        Ok(out)
    }

    /// The station's keying, from the input frames of the last 6 s (15 ms each): how long (s) his
    /// carrier has been off, and his unit (s, a dot's length) from the shorter of his on and off
    /// runs. His carrier is the bin pair richest over those frames; a frame is on above the
    /// midpoint (dB) between their lower fifth and the 98th percentile. None while the frames
    /// hold no keying 6 dB over the noise or under 8 on-runs.
    pub fn keying(&self) -> Option<(f64, f64)> {
        self.keying_at(None)
    }

    /// `keying`, the carrier taken at `hz` (the bin pair there richest), not the richest pair of
    /// all: a channel's station is at its output pitch, a stronger one beside him is not his.
    pub fn keying_at(&self, hz: Option<f64>) -> Option<(f64, f64)> {
        let frames: Vec<&[f32; BINS]> = self.hist.iter().chain(self.raw.iter()).collect();
        if frames.len() < 40 {
            return None;
        }
        let mut sum = [0f32; BINS];
        for r in &frames {
            for (s, v) in sum.iter_mut().zip(r.iter()) {
                *s += v * v;
            }
        }
        let range = match hz {
            Some(hz) => {
                let c = ((hz * FFT as f64 / crate::FS as f64).round() as usize).clamp(BIN0 + 1, BIN0 + BINS - 2) - BIN0;
                c - 1..c + 1
            }
            None => 0..BINS - 1,
        };
        let k = range.max_by(|&a, &b| (sum[a] + sum[a + 1]).total_cmp(&(sum[b] + sum[b + 1]))).unwrap();
        let env: Vec<f32> = frames.iter().map(|r| 10.0 * (r[k] * r[k] + r[k + 1] * r[k + 1] + 1e-12).log10()).collect();
        let mut sorted = env.clone();
        sorted.sort_by(f32::total_cmp);
        let (floor, peak) = (sorted[sorted.len() / 5], sorted[sorted.len() * 98 / 100]);
        if peak - floor < 6.0 {
            return None;
        }
        let thr = 0.5 * (floor + peak);
        // runs of on and off frames, the first and last (cut by the window) left out
        let mut runs: Vec<(bool, usize)> = vec![];
        for &e in &env {
            let on = e >= thr;
            match runs.last_mut() {
                Some((o, n)) if *o == on => *n += 1,
                _ => runs.push((on, 1)),
            }
        }
        let off_frames = match runs.last() {
            Some(&(false, n)) => n,
            _ => 0,
        };
        let inner = &runs[1..runs.len().saturating_sub(1).max(1)];
        if inner.iter().filter(|r| r.0).count() < 8 {
            return None;
        }
        // a dot and the gap inside a character are one unit; the shorter third of the runs. A
        // run of one frame (15 ms; a unit is 30 ms at 40 wpm) is the noise crossing the threshold.
        let mut len: Vec<usize> = inner.iter().map(|r| r.1).filter(|&n| n > 1).collect();
        if len.len() < 8 {
            return None;
        }
        len.sort_unstable();
        let unit = len[..len.len().div_ceil(3)].iter().sum::<usize>() as f64 / len.len().div_ceil(3) as f64;
        let frame_s = HOP as f64 / crate::FS as f64;
        Some((off_frames as f64 * frame_s, unit * frame_s))
    }

    /// The output frame where the audio heard so far ends: the frames put out, the look-ahead
    /// chunk(s) the model holds, and the input frames waiting for a chunk.
    pub fn heard_end_frame(&self) -> i64 {
        let m = &self.model.meta;
        self.frames_out
            + (m.lookahead_chunks * m.chunk_encoder_frames) as i64
            + (self.raw.len() * m.chunk_encoder_frames / m.chunk_input_frames) as i64
    }

    /// Push 1.5 s of silence so the last chunk runs.
    pub fn flush(&mut self) -> Result<String, Error> {
        self.push(&vec![0.0; (1.5 * crate::FS as f64) as usize])
    }

    pub fn result(&self) -> String {
        self.text.split_whitespace().collect::<Vec<_>>().join(" ")
    }
}
