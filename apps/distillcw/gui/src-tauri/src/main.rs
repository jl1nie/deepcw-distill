//! DeepCW skimmer GUI: Tauri back end.
//!
//! One worker thread owns the engine and the audio source (a WAV file played at real time or
//! faster, or a sound-card input via cpal). It applies commands from the window (single /
//! skimmer mode, close a channel, stop) and emits a `snapshot` event about ten times a second:
//! new waterfall rows, each channel's new decoder-input frames and its text, closed channels.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

mod player;
use distillcw_core::{
    decoder::Model,
    demo::{find_allcall7, load_callsigns},
    engine::{Config, Engine},
    resample::Resampler,
    ui::{DemoRun, Receive, Snapshots},
    wav::WavReader,
    FS,
};
use serde::Deserialize;
use tauri::{AppHandle, Emitter, State};

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum Source {
    Wav { path: String, speed: f64 },
    Device { name: Option<String> },
    /// few: a few callers worked with the single decoder, else a pileup worked by the skimmer
    Demo {
        seed: u64,
        rate: f64,
        wpm: f64,
        speed: f64,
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

#[derive(Default)]
struct AppState {
    tx: Mutex<Option<mpsc::Sender<Cmd>>>,
    model: Mutex<Option<Arc<Model>>>,
}

// The model is built into the program, so the exe runs on its own: H0b as a .dcwt, run by
// distillcw-tiny in int8 (DISTILLCW_FLOAT=1: float32); DISTILLCW_MODEL=path/to/x.dcwt tries
// another one.
const MODEL: &[u8] = include_bytes!("../../../../../models/s3/h0/h0.dcwt");

fn model(_app: &AppHandle, state: &AppState) -> Result<Arc<Model>, String> {
    let mut m = state.model.lock().unwrap();
    if m.is_none() {
        let float = std::env::var("DISTILLCW_FLOAT").is_ok_and(|v| v == "1");
        let loaded = match std::env::var_os("DISTILLCW_MODEL") {
            Some(p) => Model::load_as(PathBuf::from(p), float),
            None if float => Model::from_dcwt(MODEL),
            None => Model::from_dcwt_int8(MODEL),
        };
        *m = Some(loaded.map_err(|e| e.to_string())?);
    }
    Ok(m.clone().unwrap())
}

#[tauri::command]
fn autostart_wav() -> Option<String> {
    // DISTILLCW_DEMO=1 starts the pileup demo, =single the few-caller single-mode demo,
    // =contest the contest run, =snp / =snp-confirmed the contest in search and pounce with the
    // decoder's peek on / off
    if let Some(v) = std::env::var_os("DISTILLCW_DEMO") {
        return Some(if ["single", "contest", "snp", "snp-confirmed"].iter().any(|k| v == *k) { v.to_string_lossy().into_owned() } else { "demo".into() });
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
        Source::Demo { few, contest, .. } => Some(DemoRun::band(*few || *contest)),
        _ => None,
    };
    let cfg = Config {
        bw: settings.bw,
        lo: demo_band.map_or(settings.lo, |b| b.0),
        hi: demo_band.map_or(settings.hi, |b| b.1),
        thresh_db: settings.thresh_db,
        max_channels: settings.max_channels,
        reset_after: settings.reset.then_some(4.0),
        // listening only (not the demo's operator): Single follows the station sending now,
        // over by over (an over has ended after 1.2 s without its carrier)
        single_switch: demo_band.is_none().then_some(1.2),
        ..Config::default()
    };
    let (tx, rx) = mpsc::channel();
    // open the input here so errors reach the caller
    let input = Input::open(&source)?;
    let few = matches!(source, Source::Demo { few: true, .. } | Source::Demo { contest: true, .. });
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
    Demo { d: DemoRun, speed: f64 },
}

impl Input {
    fn open(s: &Source) -> Result<Self, String> {
        Ok(match s {
            Source::Wav { path, speed } => {
                Input::Wav { r: WavReader::open(path).map_err(|e| format!("{path}: {e}"))?, speed: *speed }
            }
            Source::Device { name } => Input::Device { name: name.clone() },
            Source::Demo { seed, wpm, speed, snp: true, peek, my, callers, nearby, power, .. } => Input::Demo { d: DemoRun::snp(*seed, *wpm, my, *peek).with_callers(*callers).with_nearby(*nearby).with_power(power), speed: *speed },
            Source::Demo { seed, rate, wpm, speed, few, contest, my, callers, power, .. } => {
                // real callsigns from JTDX's ALLCALL7.TXT when it is installed
                let path = find_allcall7();
                let calls = path.as_ref().and_then(|p| load_callsigns(p).ok()).unwrap_or_default();
                let calls_from = match &path {
                    Some(p) if !calls.is_empty() => format!("{} calls from {}", calls.len(), p.display()),
                    _ => "made-up calls (ALLCALL7.TXT not found)".into(),
                };
                Input::Demo { d: DemoRun::new(*seed, *rate, *wpm, *few, *contest, my, calls, calls_from).with_callers(*callers).with_power(power), speed: *speed }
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
    let (mut wav, mut demo, mut speed, _stream, rate) = match input {
        Input::Wav { r, speed } => {
            let rate = r.sample_rate;
            (Some(r), None, speed, None, rate)
        }
        Input::Device { name } => {
            let (s, rate) = open_device(&name, atx)?;
            (None, None, 1.0, Some(s), rate)
        }
        Input::Demo { d, speed } => (None, Some(d), speed, None, FS as u32),
    };
    let mut rs = Resampler::new(rate as f64);
    let mut recv = Receive::default();
    // monitor: a WAV file is heard at 1x (a sound card is already heard by its owner)
    // the demo is heard too: the band plus our own sidetone
    let mut out = if wav.is_some() || demo.is_some() { player::Player::open(output) } else { None };
    // the demo's band at a listening level, its strong stations under the AGC's ceiling
    let mut mix = distillcw_core::monitor::Monitor::new(0.04, 0.12);
    let mut snaps = Snapshots::default();
    let (mut t_wall, mut t_audio) = (Instant::now(), 0.0f64);
    let mut last_emit = Instant::now() - Duration::from_secs(1);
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
                        let mon = mix.mix(&x, &side);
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
                    let pick = Some(recv.pick(&e));
                    let _ = app.emit("snapshot", snaps.take(&mut e, Some((r.position(), r.duration)), None, pick));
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
            recv.listen(&mut e);
        }
        if last_emit.elapsed() >= Duration::from_millis(100) {
            last_emit = Instant::now();
            let pos = wav.as_ref().map(|r| (r.position(), r.duration));
            let pick = Some(match demo.as_ref() {
                Some(d) => d.pick(&e),
                None => recv.pick(&e),
            });
            let _ = app.emit("snapshot", snaps.take(&mut e, pos, demo.as_ref(), pick));
        }
    }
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
