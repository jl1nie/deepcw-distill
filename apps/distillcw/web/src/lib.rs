//! DistillCW in the browser. A [`Session`] is what the Tauri worker thread is
//! (`gui/src-tauri/src/main.rs`): the engine, the demo or a receive-only picker, and the
//! snapshots for the window, built from the same code (`distillcw_core::ui`). The pacing (real
//! time or faster), the audio in and out and the messages to the window live in
//! `gui/src/web/worker.ts`, which calls this from a Web Worker.
//!
//! The model is the app's (H0b), as a `.dcwt` blob run by distillcw-tiny in float32: the same
//! network as the app's ONNX, in pure Rust (the same text and QSOs as ONNX Runtime).

use std::sync::{Arc, OnceLock};

use distillcw_core::decoder::Model;
use distillcw_core::engine::{Config, Engine};
use distillcw_core::resample::Resampler;
use distillcw_core::ui::{DemoRun, Receive, Snapshots};
use serde::Deserialize;
use wasm_bindgen::prelude::*;

/// The app's model, H0b (`apps/distillcw/models/model_stream.onnx` is `models/s3/h0/h0_stream.onnx`;
/// this is the same checkpoint's blob).
const MODEL: &[u8] = include_bytes!("../../../../models/s3/h0/h0.dcwt");

/// Single mode, listening only: an over has ended after this long without its carrier.
const SINGLE_SWITCH_S: f64 = 1.2;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = error)]
    fn console_error(s: &str);
}

fn model() -> Result<Arc<Model>, JsError> {
    static M: OnceLock<Arc<Model>> = OnceLock::new();
    if let Some(m) = M.get() {
        return Ok(m.clone());
    }
    std::panic::set_hook(Box::new(|p| console_error(&p.to_string())));
    // as the app: a word ends once its channel's carrier is off
    distillcw_core::demo::set_quiet_end(true);
    let m = Model::from_dcwt_int8(MODEL).map_err(|e| JsError::new(&e.to_string()))?;
    Ok(M.get_or_init(|| m).clone())
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum Source {
    /// a WAV file decoded by the browser, or a sound card: audio comes through `push`
    Wav,
    Device,
    Demo {
        seed: u64,
        rate: f64,
        wpm: f64,
        #[serde(default)]
        few: bool,
        #[serde(default)]
        contest: bool,
        #[serde(default)]
        my: String,
        /// the contest in search and pounce, calling on the decoder's peek or not
        #[serde(default)]
        snp: bool,
        #[serde(default)]
        peek: bool,
        /// stations calling at once, least and most (None: the demo's own)
        #[serde(default)]
        callers: Option<(usize, usize)>,
        /// S&P: other runners near the one we are on, least and most
        #[serde(default)]
        nearby: Option<(usize, usize)>,
        /// the contest: what we send for our power (empty: ATT)
        #[serde(default)]
        power: String,
    },
}

#[derive(Deserialize)]
struct Settings {
    bw: f64,
    lo: f64,
    hi: f64,
    thresh_db: f64,
    max_channels: usize,
    reset: bool,
}

fn err(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

#[wasm_bindgen]
pub struct Session {
    e: Engine,
    demo: Option<DemoRun>,
    recv: Receive,
    snaps: Snapshots,
    rs: Resampler,
    pos: Option<(f64, f64)>,
    /// demo: what the monitor plays (band and sidetone, 3200 Hz), taken by `take_monitor`
    mon: Vec<f32>,
    mix: distillcw_core::monitor::Monitor,
}

#[wasm_bindgen]
impl Session {
    /// `source` and `settings` as the window sends them to the Tauri `start` command;
    /// `rate`: the sample rate of the audio given to `push` (unused by the demo).
    #[wasm_bindgen(constructor)]
    pub fn new(source: &str, settings: &str, rate: f64) -> Result<Session, JsError> {
        let source: Source = serde_json::from_str(source).map_err(err)?;
        let s: Settings = serde_json::from_str(settings).map_err(err)?;
        let (demo, band) = match source {
            Source::Demo { seed, rate, wpm, few, contest, my, snp, peek, callers, nearby, power } => {
                let d = if snp { DemoRun::snp(seed, wpm, &my, peek) } else { DemoRun::new(seed, rate, wpm, few, contest, &my, vec![], "made-up calls".into()) }.with_callers(callers).with_nearby(nearby).with_power(&power);
                (Some(d), Some(DemoRun::band(few || contest)))
            }
            Source::Wav | Source::Device => (None, None),
        };
        let cfg = Config {
            bw: s.bw,
            lo: band.map_or(s.lo, |b| b.0),
            hi: band.map_or(s.hi, |b| b.1),
            thresh_db: s.thresh_db,
            max_channels: s.max_channels,
            reset_after: s.reset.then_some(4.0),
            // listening only (not the demo's operator): Single follows the station sending now
            single_switch: demo.is_none().then_some(SINGLE_SWITCH_S),
            ..Config::default()
        };
        let mut e = Engine::new(model()?, cfg);
        if demo.as_ref().is_some_and(|d| d.few) {
            e.set_single_auto();
        }
        let rate = if demo.is_some() { distillcw_core::FS as f64 } else { rate };
        Ok(Session { e, demo, recv: Receive::default(), snaps: Snapshots::default(), rs: Resampler::new(rate),
            pos: None,
            mon: vec![],
            // receiver noise has unit power: a listening level 12 dB above the desktop app's for
            // a phone's speaker, the strong stations held under the AGC's ceiling; our sidetone
            // (the band is muted meanwhile) about 10 dB under the strongest stations
            mix: distillcw_core::monitor::Monitor::new(0.16, 0.15),
        })
    }

    /// Demo: one block of the band, decoded and acted on; returns its length (s). With
    /// `monitor`, the band and our sidetone go to the monitor buffer.
    pub fn demo_step(&mut self, monitor: bool) -> Result<f64, JsError> {
        let Some(d) = self.demo.as_mut() else { return Err(err("not a demo")) };
        let (x, side) = d.audio();
        if monitor {
            let m = self.mix.mix(&x, &side);
            self.mon.extend(m);
        }
        self.e.push(&self.rs.process(&x)).map_err(err)?;
        d.listen(&mut self.e).map_err(err)?;
        Ok(x.len() as f64 / distillcw_core::FS as f64)
    }

    /// Audio from a file or a sound card, at the session's rate.
    pub fn push(&mut self, x: &[f32]) -> Result<(), JsError> {
        self.e.push(&self.rs.process(x)).map_err(err)?;
        self.recv.listen(&mut self.e);
        Ok(())
    }

    /// The end of a file: decode what is left.
    pub fn flush(&mut self) -> Result<(), JsError> {
        self.e.flush().map_err(err)
    }

    pub fn take_monitor(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.mon)
    }

    /// Position and duration (s) of a file, for the window.
    pub fn set_pos(&mut self, pos: f64, duration: f64) {
        self.pos = Some((pos, duration));
    }

    /// CPU time spent (s), measured by the caller (WASM has no clock), for the load shown.
    pub fn add_cpu(&mut self, s: f64) {
        self.e.cpu_s += s;
    }

    /// The window's `snapshot` event, as JSON.
    pub fn snapshot(&mut self) -> String {
        let pick = Some(match self.demo.as_ref() {
            Some(d) => d.pick(&self.e),
            None => self.recv.pick(&self.e),
        });
        let s = self.snaps.take(&mut self.e, self.pos, self.demo.as_ref(), pick);
        serde_json::to_string(&s).unwrap_or_default()
    }

    pub fn set_single(&mut self, f: f64) -> Result<(), JsError> {
        self.e.set_single(f).map(|_| ()).map_err(err)
    }

    pub fn set_single_auto(&mut self) {
        self.e.set_single_auto();
    }

    pub fn set_skimmer(&mut self) {
        self.e.set_skimmer();
    }

    pub fn close_channel(&mut self, id: f64) {
        self.e.close(id as u64);
    }
}
