//! DistillCW on the M5Stack CoreS3 (docs/en/esp32.md). Stage 1: decode built-in test clips
//! with the model built into the image, and log the text and the time each chunk takes.
#![feature(asm_experimental_arch)]

use std::sync::mpsc::{channel, sync_channel, Receiver};
use std::sync::Mutex;
use std::time::Instant;

use esp_idf_svc::hal::cpu::Core;
use esp_idf_svc::hal::task::thread::ThreadSpawnConfiguration;

use distillcw_tiny::blob::{Aligned, Blob};
use distillcw_tiny::decoder::Decoder;
use distillcw_tiny::front::{Config as FrontConfig, Single};
use distillcw_tiny::spec::Frames;
use distillcw_tiny::model::{Model, Quant};
use distillcw_tiny::testsig::cw;
use esp_idf_svc::hal::i2c::{I2cConfig, I2cDriver};
use esp_idf_svc::hal::peripherals::Peripherals;
use esp_idf_svc::hal::units::FromValueType;
use esp_idf_svc::sys;

mod audio;
mod board;
mod display;
mod radio;
mod settings;
mod touch;
mod wifi;

/// Play the demo clips on the speaker.
const SPEAKER: bool = false;
/// At boot, run the model over the same input several times, on two cores and on one, and log
/// whether every run gave the same numbers (instead of the demo).
const CHECK_DETERMINISM: bool = false;
/// Use esp-dsp's SIMD (PIE) dot products.
const PIE: bool = true;
/// The decode task's priority: below the screen task (5), which then runs on time.
const DECODE_PRIO: u8 = 2;
/// The core-1 worker's stack, bytes (it needs under 1 KB).
const WORKER_STACK: usize = 8 * 1024;
/// The decode task's stack, bytes.
const DECODE_STACK: usize = 48 * 1024;
/// Start the decoder afresh, near the pitch, each time our own transmission ends (the radio
/// reports it over CI-V): in a CQ run the answer is a new station.
const TXRX: bool = true;

/// The receiver's CW pitch, Hz: a station within 100 Hz of it is the one tuned in.
const PITCH: f64 = 700.0;

static CLIP_40M: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/clips/40m.i16"));
static CLIP_15M: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/clips/15m.i16"));
static BLOB: &Aligned<[u8]> = &Aligned(*include_bytes!(env!("DISTILLCW_BLOB_PATH")));

// The dot products on the ESP32-S3's SIMD unit (PIE), written here and kept in internal RAM.
// esp-dsp's int8 product (dsps_dp_s8_aes3, in flash) gave wrong products now and then with
// both cores at work: the model's numbers differed from run to run on the same input (4 to 6
// runs of 6 in the check below), and the text with them ("JAEE1ABC", "W1EETW"). The same
// instructions written here, esp-dsp's loop included, gave the same numbers every time, on
// two cores and on one; why its copy goes wrong is not known. These use a branch loop.

/// The int8 dot product: whole 16-byte blocks of 16-aligned rows, else the plain one.
#[inline(never)]
#[link_section = ".iram1.distillcw_dot_i8"]
fn pie_dot_i8(a: &[i8], b: &[i8]) -> i32 {
    if a.is_empty() || a.len() % 16 != 0 || a.len() != b.len() || (a.as_ptr() as usize | b.as_ptr() as usize) % 16 != 0 {
        return distillcw_tiny::dot_i8_plain(a, b);
    }
    let out: i32;
    // SAFETY: a.len() / 16 blocks of 16 bytes from each row, both 16-aligned; q0, q1 and ACCX
    // belong to the SIMD unit (the compiler keeps nothing there)
    unsafe {
        core::arch::asm!(
            "movi {t}, 0",
            "wur.accx_0 {t}",
            "wur.accx_1 {t}",
            "1:",
            "ee.vld.128.ip q0, {pa}, 16",
            "ee.vld.128.ip q1, {pb}, 16",
            "ee.vmulas.s8.accx q0, q1",
            "addi {n}, {n}, -1",
            "bnez {n}, 1b",
            "rur.accx_0 {t}",
            pa = inout(reg) a.as_ptr() => _,
            pb = inout(reg) b.as_ptr() => _,
            n = inout(reg) a.len() / 16 => _,
            t = out(reg) out,
        );
    }
    out
}

/// The float dot product: whole blocks of 4 of 16-aligned rows (4 partial sums, as esp-dsp's),
/// else the plain one.
#[inline(never)]
#[link_section = ".iram1.distillcw_dot_f32"]
fn pie_dot(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() % 4 != 0 || a.len() != b.len() || (a.as_ptr() as usize | b.as_ptr() as usize) % 16 != 0 {
        return a.iter().zip(b).map(|(x, y)| x * y).sum();
    }
    let out: i32;
    // SAFETY: a.len() / 4 blocks of 4 floats from each row, both 16-aligned
    unsafe {
        core::arch::asm!(
            "movi {t}, 0",
            "wfr f0, {t}",
            "wfr f1, {t}",
            "wfr f2, {t}",
            "wfr f3, {t}",
            "1:",
            "ee.ldf.128.ip f11, f10, f9, f8, {pa}, 16",
            "ee.ldf.128.ip f7, f6, f5, f4, {pb}, 16",
            "madd.s f0, f4, f8",
            "madd.s f1, f5, f9",
            "madd.s f2, f6, f10",
            "madd.s f3, f7, f11",
            "addi {n}, {n}, -1",
            "bnez {n}, 1b",
            "add.s f0, f0, f1",
            "add.s f0, f0, f2",
            "add.s f0, f0, f3",
            "rfr {t}, f0",
            pa = inout(reg) a.as_ptr() => _,
            pb = inout(reg) b.as_ptr() => _,
            n = inout(reg) a.len() / 4 => _,
            t = out(reg) out,
            out("f0") _, out("f1") _, out("f2") _, out("f3") _, out("f4") _, out("f5") _,
            out("f6") _, out("f7") _, out("f8") _, out("f9") _, out("f10") _, out("f11") _,
        );
    }
    f32::from_bits(out as u32)
}

/// esp-dsp's int8 dot product, for the determinism check's comparison only.
fn dsp_dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut out = 0i32;
    // SAFETY: rows a multiple of 16 long, 16-aligned, with 16 readable bytes after them
    unsafe { esp_idf_sys::esp_dsp::dsps_dp_s8_aes3(a.as_ptr(), b.as_ptr(), &mut out, a.len() as i32) };
    out
}

/// Allocations up to `limit` bytes are tried in internal RAM first, larger ones in PSRAM.
fn set_internal_limit(limit: usize) {
    // SAFETY: a plain setting of the allocator
    unsafe { sys::heap_caps_malloc_extmem_enable(limit) };
}

/// The second core: a worker pinned to core 1 runs `job(1)` while the caller runs `job(0)`.
/// The hand-over is a few atomics, polled: a channel costs ~90 us a call, and a decoder
/// step makes ~200 calls. If the worker has not taken `job(1)` by the time the caller is
/// done with `job(0)`, the caller runs it too. An idle worker sleeps one tick at a time.
mod core1 {
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};
    use std::sync::OnceLock;
    use std::thread::Thread;

    use esp_idf_svc::hal::cpu::Core;
    use esp_idf_svc::hal::task::thread::ThreadSpawnConfiguration;

    type Job = &'static (dyn Fn(usize) + Sync);

    const IDLE: u32 = 0;
    const POSTED: u32 = 1;
    const TAKEN: u32 = 2;
    const DONE: u32 = 3;

    static STATE: AtomicU32 = AtomicU32::new(IDLE);
    /// the job's fat pointer, in two words
    static JOB: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
    /// the worker is parked (idle for a while); par2 unparks it
    static SLEEPING: AtomicBool = AtomicBool::new(false);
    static WORKER: OnceLock<Thread> = OnceLock::new();

    fn load_job() -> Job {
        let w = [JOB[0].load(Acquire), JOB[1].load(Acquire)];
        // SAFETY: written by par2 from a live `&dyn Fn(usize) + Sync` before POSTED
        unsafe { core::mem::transmute::<[usize; 2], Job>(w) }
    }

    pub fn start() {
        ThreadSpawnConfiguration {
            name: Some(c"dcw-core1"),
            stack_size: crate::WORKER_STACK,
            priority: 10,
            pin_to_core: Some(Core::Core1),
            ..Default::default()
        }
        .set()
        .expect("thread config");
        // the size given here too: std otherwise passes pthread its own default, ~4 KB
        let h = std::thread::Builder::new().stack_size(crate::WORKER_STACK).spawn(|| {
            let mut idle = 0u32;
            loop {
                if STATE.load(Acquire) == POSTED && STATE.compare_exchange(POSTED, TAKEN, AcqRel, Acquire).is_ok() {
                    load_job()(1);
                    STATE.store(DONE, Release);
                    idle = 0;
                } else {
                    idle += 1;
                    if idle > 200_000 {
                        // nothing for ~50 ms (between chunks): park until par2 wakes us
                        SLEEPING.store(true, SeqCst);
                        if STATE.load(SeqCst) != POSTED {
                            std::thread::park_timeout(std::time::Duration::from_millis(100));
                        }
                        SLEEPING.store(false, SeqCst);
                        idle = 0;
                    } else {
                        // ~0.25 us between polls, so the polling does not crowd core 0's
                        // memory accesses
                        for _ in 0..16 {
                            core::hint::spin_loop();
                        }
                    }
                }
            }
        })
        .expect("core-1 worker");
        WORKER.set(h.thread().clone()).ok();
        ThreadSpawnConfiguration::default().set().expect("thread config");
    }

    /// A [`distillcw_tiny::Par2`]; called from one thread only.
    pub fn par2(job: &(dyn Fn(usize) + Sync)) {
        // SAFETY: the job is done (by the worker or here) before this function returns
        let w = unsafe { core::mem::transmute::<&(dyn Fn(usize) + Sync), [usize; 2]>(job) };
        JOB[0].store(w[0], Release);
        JOB[1].store(w[1], Release);
        STATE.store(POSTED, SeqCst);
        if SLEEPING.load(SeqCst) {
            if let Some(w) = WORKER.get() {
                w.unpark();
            }
        }
        job(0);
        if STATE.compare_exchange(POSTED, IDLE, AcqRel, Acquire).is_ok() {
            // the worker never took it
            job(1);
            return;
        }
        while STATE.load(Acquire) != DONE {
            core::hint::spin_loop();
        }
        STATE.store(IDLE, Release);
    }
}

fn heap(label: &str) {
    // SAFETY: plain queries of the heap allocator
    let (int, ext, big) = unsafe {
        (
            sys::heap_caps_get_free_size(sys::MALLOC_CAP_INTERNAL),
            sys::heap_caps_get_free_size(sys::MALLOC_CAP_SPIRAM),
            sys::heap_caps_get_largest_free_block(sys::MALLOC_CAP_INTERNAL),
        )
    };
    log::info!("[heap] {label}: internal {} KB free (largest {} KB), PSRAM {} KB free", int / 1024, big / 1024, ext / 1024);
}

fn libm_log1p(x: f32) -> f32 {
    (1.0 + x).ln()
}

/// From the screen task to the decode task.
enum Msg {
    /// a new clip: a fresh decoder
    Start,
    Audio(Vec<f32>),
    /// a tap anywhere: hold the next station heard lately, up in frequency (round to the
    /// lowest after the highest)
    Cycle,
    /// the receiver's CW pitch changed (read from the radio), Hz
    Pitch(f64),
    /// our transmitter went on or off (read from the radio)
    Tx(bool),
    /// the clip is over: report when all audio sent is decoded
    Finish,
}

/// What the decode task tells the screen task.
#[derive(Default)]
struct Shared {
    /// new characters (b'\n' starts a new station); the screen task drains it
    out: Vec<(u8, f32)>,
    f: Option<f64>,
    pinned: bool,
    /// the stations heard lately, Hz
    cands: Vec<f64>,
    locks: usize,
    /// time of the last model step and the worst this clip, ms
    last_ms: f64,
    worst_ms: f64,
    /// 0.1 s blocks decoded since the start
    blocks: usize,
    done: bool,
}

/// The decode task: lock, channel filter, model, at a lower priority than the screen task,
/// which preempts it every 20 ms or so.
fn decode_task(model: &Model, rx: Receiver<Msg>, shared: &Mutex<Shared>) {
    let new = || {
        set_internal_limit(0);
        // the receiver's CW pitch: the demo clips put the wanted station at 700 Hz
        // on the air a station pauses while the other side of the contact sends: let go only
        // after 15 s without it (a held station never), and keep stations as candidates as long
        let s = Single::new(Decoder::new(model, Some(4.0)), FrontConfig { pitch: Some(PITCH), release: 15.0, keep: 15.0, ..FrontConfig::default() });
        set_internal_limit(64 * 1024);
        s
    };
    let mut s = new();
    for m in rx {
        match m {
            Msg::Start => {
                drop(s);
                s = new();
                *shared.lock().unwrap() = Shared::default();
            }
            Msg::Pitch(p) => s.cfg.pitch = Some(p),
            Msg::Tx(on) => s.set_tx(on),
            Msg::Cycle => match s.cycle() {
                Some(g) => log::info!("[touch] holding the station at {g:.0} Hz"),
                None => log::info!("[touch] no other station heard"),
            },
            Msg::Audio(blk) => {
                let t = Instant::now();
                let (before, locks) = (s.dec.frames_out, s.locks);
                s.push(&blk);
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                let mut sh = shared.lock().unwrap();
                if s.dec.frames_out != before && s.locks == locks {
                    sh.last_ms = ms;
                    sh.worst_ms = sh.worst_ms.max(ms);
                }
                sh.out.append(&mut s.out);
                sh.f = s.f;
                sh.pinned = s.pinned;
                sh.cands = s.candidates();
                sh.locks = s.locks;
                sh.blocks += 1;
            }
            Msg::Finish => {
                // SAFETY: asks about the calling task
                let free = unsafe { sys::uxTaskGetStackHighWaterMark(core::ptr::null_mut()) };
                log::info!("[decode] stack never used: {free} bytes of {DECODE_STACK}");
                let mut sh = shared.lock().unwrap();
                sh.out.append(&mut s.out);
                sh.done = true;
            }
        }
        // pins and next-station requests change the lock at once
        let mut sh = shared.lock().unwrap();
        sh.out.append(&mut s.out);
        sh.f = s.f;
        sh.pinned = s.pinned;
        sh.cands = s.candidates();
    }
}

/// The model on fixed random input, run after run, in a task like the decode task (with the
/// screen task's wake-ups every 20 ms); logs, for two cores and for one, how many runs differ
/// from the first. Every run should give the same numbers, and two cores the same as one.
fn check_determinism(model: &Model) {
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    const RUNS: usize = 6;
    let c = model.cfg;
    let mut seed = 0x1234_5678u32;
    set_internal_limit(0);
    let inputs: Vec<Vec<f32>> = (0..10)
        .map(|_| {
            (0..2 * c.chunk * c.freq_bins)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    (seed >> 8) as f32 / (1u32 << 24) as f32 * 3.0
                })
                .collect()
        })
        .collect();
    set_internal_limit(64 * 1024);
    let inputs = &inputs;
    // a hash of every step's log-probs
    let run = move || -> Vec<u32> {
        // the state in PSRAM, as the decoder has it
        set_internal_limit(0);
        let mut st = model.new_state();
        set_internal_limit(64 * 1024);
        let mut out = vec![0.0f32; c.chunk * distillcw_tiny::N42];
        inputs
            .iter()
            .map(|x| {
                model.step(x, &mut st, &mut out);
                out.iter().fold(0x811c_9dc5u32, |h, v| (h ^ v.to_bits()).wrapping_mul(16_777_619))
            })
            .collect()
    };
    fn here(job: &(dyn Fn(usize) + Sync)) {
        job(0);
        job(1);
    }
    static STOP: AtomicBool = AtomicBool::new(false);
    std::thread::scope(|sc| {
        ThreadSpawnConfiguration { name: Some(c"check"), stack_size: DECODE_STACK, priority: DECODE_PRIO, pin_to_core: Some(Core::Core0), ..Default::default() }
            .set()
            .expect("thread config");
        let h = std::thread::Builder::new()
            .stack_size(DECODE_STACK)
            .spawn_scoped(sc, move || {
                let mut first = None;
                type Dot = fn(&[i8], &[i8]) -> i32;
                let cases: [(&str, distillcw_tiny::Par2, Dot); 3] = [
                    ("two cores", core1::par2, pie_dot_i8),
                    ("two cores, esp-dsp's int8 product", core1::par2, dsp_dot_i8),
                    ("one core", here, pie_dot_i8),
                ];
                for (name, par, dot) in cases {
                    distillcw_tiny::set_par2(par);
                    distillcw_tiny::set_dot_i8(dot);
                    let r = run();
                    let t = Instant::now();
                    let differ = (0..RUNS).filter(|_| run() != r).count();
                    log::info!(
                        "[check] {name}: {differ} of {RUNS} runs differ from the first; {} ms a run; {}",
                        t.elapsed().as_millis() / RUNS as u128,
                        match &first {
                            None => "",
                            Some(f) if *f == r => "the same numbers as the first case",
                            Some(_) => "NOT the numbers of the first case",
                        }
                    );
                    first.get_or_insert(r);
                }
                distillcw_tiny::set_par2(core1::par2);
                distillcw_tiny::set_dot_i8(pie_dot_i8);
                STOP.store(true, SeqCst);
            })
            .expect("check task");
        ThreadSpawnConfiguration::default().set().expect("thread config");
        // SAFETY: this task's own priority
        unsafe { sys::vTaskPrioritySet(core::ptr::null_mut(), 5) };
        while !STOP.load(SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        h.join().ok();
    });
}

fn main() {
    sys::link_patches();
    esp_idf_svc::log::EspLogger::initialize_default();
    log::info!("distillcw-cores3: demo");
    heap("boot");

    let t0 = Instant::now();
    distillcw_tiny::prof::set_clock(|| unsafe { sys::esp_timer_get_time() } as u64);
    if PIE {
        distillcw_tiny::set_dot(pie_dot);
    }
    core1::start();
    distillcw_tiny::set_par2(core1::par2);
    distillcw_tiny::set_dot_i8(if PIE { pie_dot_i8 } else { distillcw_tiny::dot_i8_plain });
    // the float32 weights stay in flash (norms, depthwise convs); the int8 copies go to PSRAM
    let blob = Blob::parse(&BLOB.0).expect("model blob");
    // weights and decoder state to PSRAM; later, working buffers up to 64 KB to internal RAM
    set_internal_limit(0);
    let mut model = Model::new(&blob).expect("model");
    let q = model.quantize(Quant::All);
    let qa = model.quantize_attention();
    log::info!("[model] int8 weights {} KB; int8 attention {qa}", q / 1024);
    let c = model.cfg;
    log::info!(
        "[model] width {} x {} layers, {} heads, chunk {}, look-ahead {}, {} classes; {} tensors; loaded in {} ms",
        c.d_model,
        c.num_layers,
        c.num_heads,
        c.chunk,
        c.lookahead_chunks,
        c.num_classes,
        blob.tensors.len(),
        t0.elapsed().as_millis()
    );
    heap("model");
    if CHECK_DETERMINISM {
        check_determinism(&model);
    }

    // board and screen
    let p = Peripherals::take().expect("peripherals");
    let mut i2c = I2cDriver::new(p.i2c0, p.pins.gpio12, p.pins.gpio11, &I2cConfig::new().baudrate(400.kHz().into())).expect("i2c");
    board::init(&mut i2c).expect("board init");
    let mut screen = display::Screen::new(p.spi2, p.pins.gpio36, p.pins.gpio37, p.pins.gpio3, p.pins.gpio35).expect("screen");
    // the speaker stays off (amplifier not even enabled) unless SPEAKER is set
    let speaker = if SPEAKER {
        audio::Speaker::new(&mut i2c, p.i2s1, p.pins.gpio34, p.pins.gpio33, p.pins.gpio13).map_err(|e| log::error!("[audio] {e:?}")).ok()
    } else {
        None
    };
    let mut tp = touch::Touch::new(&mut i2c).map_err(|e| log::error!("[touch] {e:?}")).ok();
    screen.status("DistillCW  st120la  preparing clips...");
    heap("screen");

    let sysloop = esp_idf_svc::eventloop::EspSystemEventLoop::take().expect("event loop");
    let nvs = esp_idf_svc::nvs::EspDefaultNvsPartition::take().expect("nvs");
    let cfg = settings::Settings::load(&nvs);
    let source = menu(&mut screen, &mut tp, &mut i2c, cfg.complete());
    log::info!("[menu] {source:?}");
    if source == Source::Setup {
        let mut w = wifi::new(p.modem, sysloop, nvs.clone()).expect("wifi");
        // SAFETY: the hardware random number generator (radio on: true random)
        let key = format!("{:08}", unsafe { sys::esp_random() } % 100_000_000);
        let (saved_tx, saved_rx) = channel();
        let _server = wifi::setup(&mut w, nvs, "DistillCW-setup", &key, saved_tx).expect("setup page");
        screen.status("DistillCW  setup");
        screen.lines(&["On a phone, join Wi-Fi", "  DistillCW-setup", &format!("  password {key}"), "then open", "  http://192.168.4.1", ""]);
        saved_rx.recv().ok();
        screen.lines(&["Saved. Restarting...", "", "", "", "", ""]);
        std::thread::sleep(std::time::Duration::from_millis(1500));
        // SAFETY: restarts the chip
        unsafe { sys::esp_restart() };
    }

    let shared = Mutex::new(Shared::default());
    let status = Mutex::new(radio::Status::default());
    let (tx, rx) = channel::<Msg>();
    std::thread::scope(|sc| {
        // decoding runs in its own task, below this one: the screen keeps moving while a
        // chunk is computed (about 250 ms every 480 ms; 700 ms when a lock catches up)
        ThreadSpawnConfiguration { name: Some(c"decode"), stack_size: DECODE_STACK, priority: DECODE_PRIO, pin_to_core: Some(Core::Core0), ..Default::default() }
            .set()
            .expect("thread config");
        let model = &model;
        let shared = &shared;
        // the task's stack in internal RAM (allocations under the limit go there first)
        set_internal_limit(64 * 1024);
        std::thread::Builder::new()
            .stack_size(DECODE_STACK)
            .spawn_scoped(sc, move || decode_task(model, rx, shared))
            .expect("decode task");
        ThreadSpawnConfiguration::default().set().expect("thread config");
        // SAFETY: changes this task's own priority
        unsafe { sys::vTaskPrioritySet(core::ptr::null_mut(), 5) };

        let mut ui = Ui { screen, tp, i2c, tx: &tx, shared };
        if source == Source::Radio {
            // the network task: above the decoder and the screen (it only moves packets), on
            // core 0 (core 1 is the decoder's second core, which spins while it works)
            let (btx, brx) = sync_channel::<Vec<f32>>(64);
            let w = wifi::new(p.modem, sysloop, nvs).expect("wifi");
            let status = &status;
            ThreadSpawnConfiguration { name: Some(c"radio"), stack_size: 16 * 1024, priority: 6, pin_to_core: Some(Core::Core0), ..Default::default() }
                .set()
                .expect("thread config");
            std::thread::Builder::new().stack_size(16 * 1024).spawn_scoped(sc, move || radio::run(w, cfg, btx, status)).expect("radio task");
            ThreadSpawnConfiguration::default().set().expect("thread config");
            ui.radio(brx, status);
        }
        ui.demo(&speaker);
    });
    loop {
        std::thread::sleep(std::time::Duration::from_secs(60));
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Source {
    Radio,
    Demo,
    Setup,
}

/// The boot menu: a tap on a line chooses; with no tap in 5 s, the IC-705 if it is set up,
/// else the demo.
fn menu(screen: &mut display::Screen, tp: &mut Option<touch::Touch>, i2c: &mut I2cDriver<'static>, configured: bool) -> Source {
    let default = if configured { Source::Radio } else { Source::Demo };
    // three wide bands: the top of the screen down to the first gap, the middle, the bottom
    screen.lines(&[
        if configured { "> IC-705 over Wi-Fi" } else { "  IC-705 (needs Setup)" },
        "",
        "> Demo clips",
        "",
        "> Setup (Wi-Fi, radio)",
        "",
    ]);
    let t0 = Instant::now();
    let mut left = u64::MAX;
    while t0.elapsed().as_secs() < 5 {
        let l = 5 - t0.elapsed().as_secs();
        if l != left {
            left = l;
            screen.status(&format!("DistillCW st120la   {} in {l} s", if default == Source::Radio { "IC-705" } else { "demo" }));
        }
        if let Some((_, y)) = tp.as_mut().and_then(|t| t.tap(i2c)) {
            // the lines are at text rows 0, 2 and 4; the bands split halfway between them
            let pick = match display::Screen::text_row(y) {
                None if y < 120 => Some(Source::Radio),
                Some(0) => Some(Source::Radio),
                Some(1) if y < display::Screen::row_y(1) + 10 => Some(Source::Radio),
                Some(1..=2) => Some(Source::Demo),
                Some(3) if y < display::Screen::row_y(3) + 10 => Some(Source::Demo),
                _ => Some(Source::Setup),
            };
            log::info!("[menu] tap at y {y}: {pick:?}");
            match pick {
                Some(Source::Radio) if !configured => screen.status("IC-705: run Setup first"),
                Some(s) => {
                    screen.status(&format!("DistillCW st120la   {s:?}"));
                    return s;
                }
                None => {}
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    default
}

/// The screen task's side: touch, waterfall, text, footer.
struct Ui<'a> {
    screen: display::Screen,
    tp: Option<touch::Touch>,
    i2c: I2cDriver<'static>,
    tx: &'a std::sync::mpsc::Sender<Msg>,
    shared: &'a Mutex<Shared>,
}

/// One stretch of decoding (a clip, or the radio from connection on): the waterfall's state
/// and the text so far.
struct View {
    frames: Frames,
    noise: f32,
    k: usize,
    blocks: usize,
    text: Vec<(u8, f32)>,
    shown: usize,
    /// how far the decoder is behind the audio, s; the most so far
    behind: f64,
    worst_behind: f64,
}

impl View {
    fn new() -> Self {
        Self { frames: Frames::new(), noise: 0.0, k: 0, blocks: 0, text: Vec::new(), shown: usize::MAX, behind: 0.0, worst_behind: 0.0 }
    }
}

impl Ui<'_> {
    /// A tap moves to the next station.
    fn touch(&mut self) {
        if self.tp.as_mut().and_then(|tp| tp.tap(&mut self.i2c)).is_some() {
            self.tx.send(Msg::Cycle).ok();
        }
    }

    /// A 0.1 s block: to the decoder, the waterfall; then the text and the footer.
    fn block(&mut self, v: &mut View, blk: &[f32]) {
        self.tx.send(Msg::Audio(blk.to_vec())).ok();
        let mut cols: Vec<[f32; 65]> = Vec::new();
        // the waterfall: the input's own spectrogram, scaled by a running 90 % level
        let (noise, k) = (&mut v.noise, &mut v.k);
        v.frames.push(blk, |r| {
            let mut s = *r;
            s.sort_by(|a, b| a.total_cmp(b));
            let q = s[58];
            *noise = if *noise == 0.0 { q } else { 0.97 * *noise + 0.03 * q };
            if *k % 2 == 0 {
                let nz = noise.max(1e-9);
                cols.push(core::array::from_fn(|i| libm_log1p(r[i] / nz) / 3.0));
            }
            *k += 1;
        });
        let (f, pinned, last_ms, worst, cands, done) = {
            let mut sh = self.shared.lock().unwrap();
            v.text.append(&mut sh.out);
            (sh.f, sh.pinned, sh.last_ms, sh.worst_ms, sh.cands.clone(), sh.blocks)
        };
        // audio handed to the decoder and not yet decoded (this block included)
        v.behind = (v.blocks + 1).saturating_sub(done) as f64 * 0.1;
        v.worst_behind = v.worst_behind.max(v.behind);
        self.screen.waterfall(&cols, f, &cands);
        if v.text.len() != v.shown {
            self.screen.text(&v.text[v.text.len().saturating_sub(400)..]);
            v.shown = v.text.len();
        }
        if v.blocks % 5 == 0 {
            // SAFETY: a plain query of the heap
            let free = unsafe { sys::heap_caps_get_free_size(sys::MALLOC_CAP_INTERNAL) } / 1024;
            let lock = match (f, pinned) {
                (Some(f), true) => format!("HOLD {f:.0} Hz"),
                (Some(f), false) => format!("LOCK {f:.0} Hz"),
                (None, _) => "searching".into(),
            };
            let _ = (last_ms, worst);
            self.screen.footer(&format!("{lock}  behind {:.1} s (max {:.1})  SRAM {free} KB", v.behind, v.worst_behind));
        }
        v.blocks += 1;
    }

    /// The IC-705: blocks as they come; the status line from the radio's state.
    fn radio(&mut self, blocks: Receiver<Vec<f32>>, status: &Mutex<radio::Status>) -> ! {
        self.tx.send(Msg::Start).ok();
        self.screen.clear_text();
        let mut v = View::new();
        let (mut line, mut pitch) = (String::new(), None);
        let mut on_air = false;
        let mut t_line = Instant::now();
        let (mut t_text, mut logged) = (Instant::now(), 0usize);
        loop {
            self.touch();
            // the new text to the log every 10 s
            if t_text.elapsed().as_secs() >= 10 && v.text.len() > logged {
                t_text = Instant::now();
                let new: String = v.text[logged..].iter().map(|c| if c.0 == b'\n' { '/' } else { c.0 as char }).collect();
                logged = v.text.len();
                let (f, worst) = {
                    let sh = self.shared.lock().unwrap();
                    (sh.f, sh.worst_ms)
                };
                log::info!("[text] {new:?} (lock {f:?}, worst chunk {worst:.0} ms; behind {:.1} s, at most {:.1})", v.behind, v.worst_behind);
            }
            // our own transmission over: whoever answers is a new station (Single::set_tx)
            if TXRX {
                let now = status.lock().unwrap().tx;
                if now != on_air {
                    on_air = now;
                    self.tx.send(Msg::Tx(now)).ok();
                }
            }
            match blocks.recv_timeout(std::time::Duration::from_millis(20)) {
                Ok(b) => self.block(&mut v, &b),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(_) => loop {
                    std::thread::sleep(std::time::Duration::from_secs(60));
                },
            }
            if t_line.elapsed().as_millis() >= 250 {
                t_line = Instant::now();
                let st = status.lock().unwrap().clone();
                if st.pitch.is_some() && st.pitch != pitch {
                    pitch = st.pitch;
                    self.tx.send(Msg::Pitch(st.pitch.unwrap())).ok();
                }
                let l = match (st.live, st.freq) {
                    (true, Some(f)) => format!(
                        "IC-705 {:.2} kHz {}{}",
                        f as f64 / 1000.0,
                        st.mode.map(distillcw_icom::mode_name).unwrap_or(""),
                        st.pitch.map(|p| format!("  pitch {p:.0}")).unwrap_or_default()
                    ),
                    _ => format!("IC-705: {}", st.state),
                };
                if l != line {
                    self.screen.status(&l);
                    line = l;
                }
            }
        }
    }

    /// The demo clips, over and over, each in real time.
    fn demo(&mut self, speaker: &Option<audio::Speaker>) -> ! {
        let i16s = |b: &[u8]| -> std::sync::Arc<Vec<f32>> { b.chunks(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32767.0).collect::<Vec<f32>>().into() };
        self.screen.status("DistillCW  st120la  preparing clips...");
        let clips: [(&str, std::sync::Arc<Vec<f32>>); 5] = [
            ("40m: +3 dB, QSB, QRM", i16s(CLIP_40M)),
            ("15m: DX -10 dB, QSB", i16s(CLIP_15M)),
            ("+1 dB", cw("CQ CQ DE JA1ABC JA1ABC K", 25.0, 700.0, 0.7, 1.0, 1.0, 1).into()),
            ("-10 dB", cw("TEST DE W1AW 599 TU", 22.0, 820.0, 1.3, 1.0, -10.0, 2).into()),
            ("-5 dB, gap", {
                let mut g = cw("CQ CQ DE JA1ABC JA1ABC K", 25.0, 700.0, 0.5, 0.0, -5.0, 3);
                g.extend(cw("JA1ABC DE K1XYZ 5NN TU", 28.0, 700.0, 9.0, 1.0, -5.0, 4));
                g.into()
            }),
        ];
        let silence = vec![0.0f32; 4800];
        // the demo clips put the wanted station at 700 Hz
        self.tx.send(Msg::Pitch(PITCH)).ok();
        loop {
        for (name, audio) in clips.iter() {
            self.tx.send(Msg::Start).ok();
            self.tx.send(Msg::Pitch(PITCH)).ok();
            self.screen.status(&format!("DistillCW st120la  {name}"));
            self.screen.clear_text();
            if let Some(sp) = speaker {
                sp.play(audio.clone());
            }
            let mut v = View::new();
            let t0 = Instant::now();
            // real time: one 0.1 s block every 0.1 s
            for (k, blk) in audio.chunks(320).chain(silence.chunks(320)).enumerate() {
                let due = std::time::Duration::from_millis(100 * k as u64);
                // wait for the block's time, reading the touch panel meanwhile
                loop {
                    self.touch();
                    match due.checked_sub(t0.elapsed()) {
                        Some(w) if w > std::time::Duration::from_millis(20) => std::thread::sleep(std::time::Duration::from_millis(20)),
                        Some(w) => {
                            std::thread::sleep(w);
                            break;
                        }
                        None => break,
                    }
                }
                self.block(&mut v, blk);
            }
            // let the decoder catch up, then show the rest
            self.tx.send(Msg::Finish).ok();
            let (locks, f, worst) = loop {
                std::thread::sleep(std::time::Duration::from_millis(50));
                let mut sh = self.shared.lock().unwrap();
                if sh.done {
                    v.text.append(&mut sh.out);
                    break (sh.locks, sh.f, sh.worst_ms);
                }
            };
            self.screen.text(&v.text[v.text.len().saturating_sub(400)..]);
            let all: String = v.text.iter().map(|c| if c.0 == b'\n' { '/' } else { c.0 as char }).collect();
            log::info!("[demo] {name}: {:?}; {} locks, now {:?}; worst chunk {:.0} ms", all, locks, f, worst);
            std::thread::sleep(std::time::Duration::from_secs(2));
        }
        }
    }
}
