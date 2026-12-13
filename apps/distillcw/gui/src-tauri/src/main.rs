//! DeepCW skimmer GUI: Tauri back end.
//!
//! One worker thread owns the engine and the audio source (a WAV file played at real time or
//! faster, or a sound-card input via cpal). It applies commands from the window (single /
//! skimmer mode, close a channel, stop) and emits a `snapshot` event about ten times a second:
//! new waterfall rows, each channel's new decoder-input frames and its text, closed channels.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

mod player;
use distillcw_core::{
    decoder::Model,
    demo::{Pitch, edit_distance, find_allcall7, load_callsigns, Demo, Listener, PickAdvice, PickView, Picker, Qso, Rounds, Sent, Stats},
    engine::{Closed, Config, Engine, Line, Mode, WF_FFT},
    resample::Resampler,
    wav::WavReader,
    FS,
};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, State};

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum Source {
    Wav { path: String, speed: f64 },
    Device { name: Option<String> },
    /// few: a few callers worked with the single decoder, else a pileup worked by the skimmer
    Demo { seed: u64, rate: f64, wpm: f64, speed: f64, #[serde(default)] few: bool },
}

#[derive(Debug, Clone, Deserialize)]
struct Settings {
    bw: f64,
    lo: f64,
    hi: f64,
    thresh_db: f64,
    max_channels: usize,
    reset: bool,
    /// monitor output device; None = system default
    #[serde(default)]
    output: Option<String>,
}

enum Cmd {
    Single(f64),
    SingleAuto,
    Skimmer,
    Close(u64),
    Speed(f64),
    Stop,
}

#[derive(Serialize, Clone)]
struct ChannelDto {
    id: u64,
    f: f64,
    pinned: bool,
    level_db: f64,
    resets: usize,
    lines: Vec<Line>,
    /// new decoder-input frames, row-major [rows × 65], 0..255 = log1p(|X|/noise) × 40
    spec: Vec<u8>,
}

#[derive(Serialize, Clone)]
struct Snapshot {
    t: f64,
    mode: Mode,
    /// engine CPU time / audio time
    load: f64,
    /// new waterfall rows, dB, bins of FS/WF_FFT Hz from 0
    wf: Vec<Vec<i16>>,
    wf_df: f64,
    channels: Vec<ChannelDto>,
    closed: Vec<Closed>,
    pos: Option<f64>,
    duration: Option<f64>,
    demo: Option<DemoDto>,
    /// whom to pick up: the picker's advice and this round's calls and fragments
    pick: Option<PickDto>,
}

#[derive(Serialize, Clone)]
struct PickDto {
    #[serde(flatten)]
    view: PickView,
    /// demo: the truth for each word (same order) and the callers not copied
    truth: Option<PickTruth>,
}

#[derive(Serialize, Clone)]
struct PickTruth {
    /// per word: copied right (a call) or part of a real call (a fragment)
    ok: Vec<bool>,
    /// per word: the caller it was most likely (None: nobody close)
    call: Vec<Option<String>>,
    /// stations that sent their call this round and were not copied (once the burst is over)
    missed: Vec<OnAir>,
}

#[derive(Serialize, Clone)]
struct OnAir {
    call: String,
    f: f64,
    snr: f64,
    wpm: f64,
    text: String,
}

#[derive(Serialize, Clone)]
struct DemoDto {
    /// "pileup" or "single"
    kind: &'static str,
    my: String,
    wpm: f64,
    state: String,
    stats: Stats,
    /// what we are sending now, if anything
    sending: Option<Sent>,
    sends: Vec<Sent>,
    log: Vec<Qso>,
    /// truth: stations transmitting now
    on_air: Vec<OnAir>,
    /// pileup: callers waiting; snp: stations on the band
    waiting: usize,
    /// where the callsigns come from
    calls_from: String,
    /// the station we are answering now: (call as we copied it, frequency)
    working: Option<(String, f64)>,
    /// the band the callers fall in, Hz
    band: (f64, f64),
    /// the engine channel of that station (it may have closed since)
    working_ch: Option<u64>,
}

/// The demo and whether it is the few-caller one worked in single mode.
struct DemoRun {
    d: Box<Demo>,
    few: bool,
}

impl DemoRun {
    fn audio(&mut self) -> (Vec<f32>, Vec<f32>) {
        self.d.audio()
    }
    fn listen(&mut self, e: &mut Engine) -> Result<(), distillcw_core::decoder::Error> {
        self.d.listen(e)
    }
}

fn demo_dto(run: &DemoRun, calls_from: &str) -> DemoDto {
    let d = &run.d;
    let (t, op) = (d.t(), &d.op);
    let tail = |n: usize, len: usize| len.saturating_sub(n);
    DemoDto {
        kind: if run.few { "single" } else { "pileup" },
        my: op.my.clone(),
        wpm: op.keying.wpm,
        state: serde_json::to_value(op.state).ok().and_then(|v| v.as_str().map(String::from)).unwrap_or_default(),
        stats: op.stats.clone(),
        sending: op.sends.last().filter(|s| t < s.t1 + 0.3).cloned(),
        sends: op.sends[tail(40, op.sends.len())..].to_vec(),
        log: op.log[tail(200, op.log.len())..].to_vec(),
        on_air: d.world.on_air(t).into_iter().map(|x| OnAir { call: x.who.clone(), f: x.f, snr: x.snr, wpm: x.wpm, text: x.text.clone() }).collect(),
        waiting: d.world.pool.len(),
        calls_from: calls_from.into(),
        working: (op.state == distillcw_core::demo::State::Exchange).then(|| (op.sent.clone(), op.lock_f.unwrap_or(0.0))),
        band: d.world.pitch.band(),
        working_ch: if op.state == distillcw_core::demo::State::Exchange { op.lock_ch } else { None },
    }
}

/// The picker's view with the demo's truth: who really called this round.
fn pick_truth(run: &DemoRun, v: PickView) -> PickDto {
    let d = &run.d;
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
        let mut m: Vec<OnAir> = round
            .iter()
            .filter(|x| x.text.split_whitespace().any(|k| k == x.who) && !v.words.iter().any(|w| w.text == x.who))
            .map(|x| OnAir { call: x.who.clone(), f: x.f, snr: x.snr, wpm: x.wpm, text: x.text.clone() })
            .collect();
        m.dedup_by(|a, b| a.call == b.call);
        m
    } else {
        vec![]
    };
    PickDto { view: v, truth: Some(PickTruth { ok, call, missed }) }
}

#[derive(Default)]
struct AppState {
    tx: Mutex<Option<mpsc::Sender<Cmd>>>,
    model: Mutex<Option<Arc<Model>>>,
}

// The model is built into the program, so the exe runs on its own;
// DISTILLCW_MODEL=path/to/x_stream.onnx (with its .json) tries another one.
const MODEL_ONNX: &[u8] = include_bytes!("../../../models/model_stream.onnx");
const MODEL_META: &[u8] = include_bytes!("../../../models/model_stream.onnx.json");

fn model(_app: &AppHandle, state: &AppState) -> Result<Arc<Model>, String> {
    let mut m = state.model.lock().unwrap();
    if m.is_none() {
        let loaded = match std::env::var_os("DISTILLCW_MODEL") {
            Some(p) => Model::load(PathBuf::from(p)),
            None => Model::from_memory(MODEL_ONNX, MODEL_META),
        };
        *m = Some(loaded.map_err(|e| e.to_string())?);
    }
    Ok(m.clone().unwrap())
}

#[tauri::command]
fn autostart_wav() -> Option<String> {
    // DISTILLCW_DEMO=1 starts the pileup demo, =single the few-caller single-mode demo
    if let Some(v) = std::env::var_os("DISTILLCW_DEMO") {
        return Some(if v == "single" { "single".into() } else { "demo".into() });
    }
    std::env::var("DISTILLCW_WAV").ok().filter(|s| !s.is_empty())
}

#[tauri::command]
fn output_devices() -> Vec<String> {
    player::output_devices()
}

#[tauri::command]
fn input_devices() -> Result<Vec<String>, String> {
    let host = cpal::default_host();
    let devs = host.input_devices().map_err(|e| e.to_string())?;
    Ok(devs.filter_map(|d| d.description().ok().map(|x| x.name().to_string())).collect())
}

#[tauri::command]
fn start(app: AppHandle, state: State<'_, AppState>, source: Source, settings: Settings) -> Result<(), String> {
    stop(state.clone());
    let model = model(&app, &state)?;
    // the demo's callers fall in its pitch model's band
    let demo_band = match &source {
        Source::Demo { few: true, .. } => Some(Pitch::single().band()),
        Source::Demo { .. } => Some(Pitch::pileup().band()),
        _ => None,
    };
    let cfg = Config {
        bw: settings.bw,
        lo: demo_band.map_or(settings.lo, |b| b.0),
        hi: demo_band.map_or(settings.hi, |b| b.1),
        thresh_db: settings.thresh_db,
        max_channels: settings.max_channels,
        reset_after: settings.reset.then_some(4.0),
        ..Config::default()
    };
    let (tx, rx) = mpsc::channel();
    // open the input here so errors reach the caller
    let input = Input::open(&source)?;
    let few = matches!(source, Source::Demo { few: true, .. });
    *state.tx.lock().unwrap() = Some(tx);
    std::thread::spawn(move || {
        let mut eng = Engine::new(model, cfg);
        if few {
            eng.set_single_auto();
        }
        if let Err(e) = worker(&app, eng, input, rx, settings.output.as_deref()) {
            let _ = app.emit("error", e);
        }
        let _ = app.emit("stopped", ());
    });
    Ok(())
}

#[tauri::command]
fn stop(state: State<'_, AppState>) {
    if let Some(tx) = state.tx.lock().unwrap().take() {
        let _ = tx.send(Cmd::Stop);
    }
}

fn send(state: &State<'_, AppState>, c: Cmd) {
    if let Some(tx) = state.tx.lock().unwrap().as_ref() {
        let _ = tx.send(c);
    }
}

#[tauri::command]
fn set_single(state: State<'_, AppState>, f: f64) {
    send(&state, Cmd::Single(f));
}

/// Single mode: lock onto the next station that appears and follow it.
#[tauri::command]
fn set_single_auto(state: State<'_, AppState>) {
    send(&state, Cmd::SingleAuto);
}

#[tauri::command]
fn set_skimmer(state: State<'_, AppState>) {
    send(&state, Cmd::Skimmer);
}

#[tauri::command]
fn close_channel(state: State<'_, AppState>, id: u64) {
    send(&state, Cmd::Close(id));
}

#[tauri::command]
fn set_volume(v: f32) {
    player::set_volume(v);
}

#[tauri::command]
fn set_speed(state: State<'_, AppState>, speed: f64) {
    send(&state, Cmd::Speed(speed));
}

// ---------------------------------------------------------------- audio input
enum Input {
    Wav { r: WavReader, speed: f64 },
    // the cpal stream is not Send on every platform: it is built in the worker
    Device { name: Option<String> },
    Demo { d: DemoRun, speed: f64, calls_from: String },
}

impl Input {
    fn open(s: &Source) -> Result<Self, String> {
        Ok(match s {
            Source::Wav { path, speed } => {
                Input::Wav { r: WavReader::open(path).map_err(|e| format!("{path}: {e}"))?, speed: *speed }
            }
            Source::Device { name } => Input::Device { name: name.clone() },
            Source::Demo { seed, rate, wpm, speed, few } => {
                // real callsigns from JTDX's ALLCALL7.TXT when it is installed
                let path = find_allcall7();
                let calls = path.as_ref().and_then(|p| load_callsigns(p).ok()).unwrap_or_default();
                let calls_from = match &path {
                    Some(p) if !calls.is_empty() => format!("{} calls from {}", calls.len(), p.display()),
                    _ => "made-up calls (ALLCALL7.TXT not found)".into(),
                };
                // few: a quiet frequency, a few callers at a time, worked with the single decoder
                let d = if *few {
                    DemoRun { d: Box::new(Demo::new(*seed, "XX9DX", *wpm, *rate, 4, 3, calls, Pitch::single())), few: true }
                } else {
                    DemoRun { d: Box::new(Demo::new(*seed, "XX9DX", *wpm, *rate, 60, 10, calls, Pitch::pileup())), few: false }
                };
                let mut d = d;
                d.d.op.picker.crowd = picker_rule();
                d.d.op.picker.theta = if *few { Picker::THETA_SINGLE } else { Picker::THETA_PILEUP };
                Input::Demo { d, speed: *speed, calls_from }
            }
        })
    }
}

fn open_device(name: &Option<String>, tx: mpsc::Sender<Vec<f32>>) -> Result<(cpal::Stream, u32), String> {
    let host = cpal::default_host();
    let dev = match name {
        Some(n) => host
            .input_devices()
            .map_err(|e| e.to_string())?
            .find(|d| d.description().map(|x| x.name() == n).unwrap_or(false))
            .ok_or_else(|| format!("input device not found: {n}"))?,
        None => host.default_input_device().ok_or("no input device")?,
    };
    let sc = dev.default_input_config().map_err(|e| e.to_string())?;
    let ch = sc.channels() as usize;
    let rate = sc.sample_rate();
    let cfg = sc.config();
    let err = |e| eprintln!("audio input: {e}");
    macro_rules! build {
        ($t:ty, $conv:expr) => {{
            let tx = tx.clone();
            dev.build_input_stream::<$t, _, _>(
                cfg,
                move |d: &[$t], _| {
                    let conv = $conv;
                    let mono: Vec<f32> =
                        d.chunks(ch).map(|c| c.iter().map(|&v| conv(v)).sum::<f32>() / ch as f32).collect();
                    let _ = tx.send(mono);
                },
                err,
                None,
            )
        }};
    }
    let stream = match sc.sample_format() {
        cpal::SampleFormat::F32 => build!(f32, |v: f32| v),
        cpal::SampleFormat::I16 => build!(i16, |v: i16| v as f32 / 32768.0),
        cpal::SampleFormat::I32 => build!(i32, |v: i32| v as f32 / 2147483648.0),
        cpal::SampleFormat::U16 => build!(u16, |v: u16| (v as f32 - 32768.0) / 32768.0),
        f => return Err(format!("unsupported sample format {f:?}")),
    }
    .map_err(|e| e.to_string())?;
    stream.play().map_err(|e| e.to_string())?;
    Ok((stream, rate))
}

// ---------------------------------------------------------------- worker
fn worker(app: &AppHandle, mut e: Engine, input: Input, rx: mpsc::Receiver<Cmd>, output: Option<&str>) -> Result<(), String> {
    let (atx, arx) = mpsc::channel::<Vec<f32>>();
    let mut calls_from = String::new();
    let (mut wav, mut demo, mut speed, _stream, rate) = match input {
        Input::Wav { r, speed } => {
            let rate = r.sample_rate;
            (Some(r), None, speed, None, rate)
        }
        Input::Device { name } => {
            let (s, rate) = open_device(&name, atx)?;
            (None, None, 1.0, Some(s), rate)
        }
        Input::Demo { d, speed, calls_from: c } => {
            calls_from = c;
            (None, Some(d), speed, None, FS as u32)
        }
    };
    let mut rs = Resampler::new(rate as f64);
    // a receive-only source: the picker finds rounds from gaps on the band (the demo's
    // operator has its own picker, which knows when we sent)
    let mut ears = Listener::default();
    let mut picker = Picker::new("", Rounds::Gap(1.6));
    picker.crowd = picker_rule();
    // monitor: a WAV file is heard at 1x (a sound card is already heard by its owner)
    // the demo is heard too: the band plus our own sidetone
    let mut out = if wav.is_some() || demo.is_some() { player::Player::open(output) } else { None };
    let mut sent: HashMap<u64, u64> = HashMap::new(); // channel id -> spec frames sent
    let mut closed_sent = 0;
    let (mut t_wall, mut t_audio) = (Instant::now(), 0.0f64);
    let mut last_emit = Instant::now() - Duration::from_secs(1);
    let mut cpu0 = (0.0, 0.0);
    loop {
        for c in rx.try_iter() {
            let r = match c {
                Cmd::Stop => return Ok(()),
                Cmd::Single(f) => e.set_single(f).map(|_| ()),
                Cmd::SingleAuto => {
                    e.set_single_auto();
                    Ok(())
                }
                Cmd::Skimmer => {
                    e.set_skimmer();
                    Ok(())
                }
                Cmd::Close(id) => {
                    e.close(id);
                    Ok(())
                }
                Cmd::Speed(s) => {
                    speed = s;
                    if let Some(p) = out.as_mut() {
                        p.clear();
                    }
                    (t_wall, t_audio) = (Instant::now(), 0.0);
                    Ok(())
                }
            };
            r.map_err(|x| x.to_string())?;
        }
        // audio
        let x = match (&mut wav, &mut demo) {
            (_, Some(d)) => {
                let (x, side) = d.audio();
                t_audio += x.len() as f64 / rate as f64;
                if speed == 1.0 {
                    if let Some(p) = out.as_mut() {
                        // receiver noise has unit power: bring it down to a listening level
                        let mon: Vec<f32> = x.iter().zip(&side).map(|(a, b)| 0.04 * a + 0.12 * b).collect();
                        p.push(&mon, rate as f64);
                    }
                }
                if speed > 0.0 {
                    let due = t_wall + Duration::from_secs_f64(t_audio / speed);
                    if let Some(d) = due.checked_duration_since(Instant::now()) {
                        std::thread::sleep(d);
                    }
                }
                x
            }
            (Some(r), None) => {
                let x = r.read(0.1).map_err(|x| x.to_string())?;
                if x.is_empty() {
                    e.flush().map_err(|x| x.to_string())?;
                    let pick = Some(PickDto { view: picker.view(e.t()), truth: None });
                    emit(app, &mut e, &mut sent, &mut closed_sent, cpu0, Some((r.position(), r.duration)), None, pick);
                    return Ok(());
                }
                t_audio += x.len() as f64 / rate as f64;
                if speed == 1.0 {
                    if let Some(p) = out.as_mut() {
                        p.push(&x, rate as f64);
                    }
                }
                if speed > 0.0 {
                    let due = t_wall + Duration::from_secs_f64(t_audio / speed);
                    if let Some(d) = due.checked_duration_since(Instant::now()) {
                        std::thread::sleep(d);
                    }
                }
                x
            }
            (None, None) => match arx.recv_timeout(Duration::from_millis(200)) {
                Ok(mut x) => {
                    for y in arx.try_iter() {
                        x.extend(y);
                    }
                    x
                }
                Err(mpsc::RecvTimeoutError::Timeout) => vec![],
                Err(_) => return Err("audio input closed".into()),
            },
        };
        e.push(&rs.process(&x)).map_err(|x| x.to_string())?;
        if let Some(d) = demo.as_mut() {
            d.listen(&mut e).map_err(|x| x.to_string())?;
        } else {
            picker.theta = if e.mode == distillcw_core::engine::Mode::Single { Picker::THETA_SINGLE } else { Picker::THETA_PILEUP };
            picker.listen(ears.take(&mut e, ""));
        }
        if last_emit.elapsed() >= Duration::from_millis(100) {
            last_emit = Instant::now();
            let pos = wav.as_ref().map(|r| (r.position(), r.duration));
            let pick = Some(match demo.as_ref() {
                Some(d) => {
                    // demo: the station picked up is the one the operator works, until it logs it
                    let op = &d.d.op;
                    let mut v = op.picker.view(e.t());
                    v.picked = (op.state == distillcw_core::demo::State::Exchange)
                        .then(|| PickAdvice { text: op.sent.clone(), f: op.lock_f.unwrap_or(0.0), ch: op.lock_ch, partial: false });
                    pick_truth(d, v)
                }
                None => PickDto { view: picker.view(e.t()), truth: None },
            });
            cpu0 = emit(app, &mut e, &mut sent, &mut closed_sent, cpu0, pos, demo.as_ref().map(|d| (d, calls_from.as_str())), pick);
        }
    }
}

fn emit(
    app: &AppHandle,
    e: &mut Engine,
    sent: &mut HashMap<u64, u64>,
    closed_sent: &mut usize,
    cpu0: (f64, f64),
    pos: Option<(f64, f64)>,
    demo: Option<(&DemoRun, &str)>,
    pick: Option<PickDto>,
) -> (f64, f64) {
    let wf = std::mem::take(&mut e.wf_rows)
        .into_iter()
        .map(|r| r.into_iter().map(|v| v.round().clamp(-200.0, 200.0) as i16).collect())
        .collect();
    let mut chans = vec![];
    for ch in &e.channels {
        let d = &ch.dec;
        let done = sent.entry(ch.id).or_insert(0);
        let new = ((d.spec_count - *done) as usize).min(d.spec_out.len());
        *done = d.spec_count;
        let spec = d.spec_out[d.spec_out.len() - new..]
            .iter()
            .flat_map(|r| r.iter().map(|&v| (v * 40.0).clamp(0.0, 255.0) as u8))
            .collect();
        let lines = ch.lines.iter().rev().take(30).rev().cloned().collect();
        chans.push(ChannelDto {
            id: ch.id,
            f: ch.f,
            pinned: ch.pinned,
            level_db: ch.level_db,
            resets: d.resets,
            lines,
            spec,
        });
    }
    sent.retain(|id, _| e.channels.iter().any(|c| c.id == *id));
    let closed = e.closed[*closed_sent..].to_vec();
    *closed_sent = e.closed.len();
    let (t, cpu) = (e.t(), e.cpu_s);
    let load = if t > cpu0.0 { (cpu - cpu0.1) / (t - cpu0.0) } else { 0.0 };
    let _ = app.emit(
        "snapshot",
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
            demo: demo.map(|(d, c)| demo_dto(d, c)),
            pick,
        },
    );
    (t, cpu)
}

/// The picker as measured best (2026-12-13): the earliest of the sure, clear and unambiguous
/// calls; a call copied twice gets no credit (calling twice is bad manners).
fn picker_rule() -> distillcw_core::demo::Crowd {
    let mut c = distillcw_core::demo::Crowd::off();
    c.reliable_first = true;
    c.twice_ok = false;
    c
}

fn main() {
    // a word ends once its channel's carrier is off (DISTILLCW_QUIET=0 turns it off)
    if std::env::var_os("DISTILLCW_QUIET").is_none() {
        // SAFETY: before any other thread starts
        unsafe { std::env::set_var("DISTILLCW_QUIET", "1") };
    }
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            autostart_wav,
            input_devices,
            output_devices,
            start,
            stop,
            set_single,
            set_single_auto,
            set_skimmer,
            close_channel,
            set_speed,
            set_volume
        ])
        .run(tauri::generate_context!())
        .expect("error while running the DeepCW skimmer");
}
