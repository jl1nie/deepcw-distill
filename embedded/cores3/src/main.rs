//! DistillCW on the M5Stack CoreS3 (docs/en/esp32.md). Stage 1: decode built-in test clips
//! with the model built into the image, and log the text and the time each chunk takes.

use std::time::Instant;

use distillcw_tiny::blob::{Aligned, Blob};
use distillcw_tiny::decoder::Decoder;
use distillcw_tiny::model::{Model, Quant};
use distillcw_tiny::testsig::cw;
use esp_idf_svc::sys;

static BLOB: &Aligned<[u8]> = &Aligned(*include_bytes!(env!("DISTILLCW_BLOB_PATH")));

/// esp-dsp's dot product for the ESP32-S3 (SIMD loads when both rows are 16-aligned and the
/// length is a multiple of 4, its plain assembly loop otherwise).
fn dsp_dot(a: &[f32], b: &[f32]) -> f32 {
    let mut out = 0.0f32;
    // SAFETY: two readable rows of a.len() floats, one writable float
    unsafe { esp_idf_sys::esp_dsp::dsps_dotprod_f32_aes3(a.as_ptr(), b.as_ptr(), &mut out, a.len() as i32) };
    out
}

/// esp-dsp's int8 dot product (ESP32-S3 SIMD): rows a multiple of 16 long, 16-aligned, with
/// 16 readable bytes after them (distillcw-tiny's int8 layers lay them out so).
fn dsp_dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut out = 0i32;
    // SAFETY: as above; one writable i32
    unsafe { esp_idf_sys::esp_dsp::dsps_dp_s8_aes3(a.as_ptr(), b.as_ptr(), &mut out, a.len() as i32) };
    out
}

/// Allocations up to `limit` bytes are tried in internal RAM first, larger ones in PSRAM.
fn set_internal_limit(limit: usize) {
    // SAFETY: a plain setting of the allocator
    unsafe { sys::heap_caps_malloc_extmem_enable(limit) };
}

/// The second core: a worker pinned to core 1 runs `job(1)` while the caller runs `job(0)`.
mod core1 {
    use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
    use std::sync::{Mutex, OnceLock};

    use esp_idf_svc::hal::cpu::Core;
    use esp_idf_svc::hal::task::thread::ThreadSpawnConfiguration;

    type Job = &'static (dyn Fn(usize) + Sync);

    struct Link {
        go: SyncSender<Job>,
        done: Receiver<()>,
    }

    static LINK: OnceLock<Mutex<Link>> = OnceLock::new();

    pub fn start() {
        let (go, go_rx) = sync_channel::<Job>(1);
        let (done_tx, done) = sync_channel::<()>(1);
        ThreadSpawnConfiguration {
            name: Some(c"dcw-core1"),
            stack_size: 16 * 1024,
            priority: 10,
            pin_to_core: Some(Core::Core1),
            ..Default::default()
        }
        .set()
        .expect("thread config");
        std::thread::spawn(move || {
            while let Ok(job) = go_rx.recv() {
                job(1);
                done_tx.send(()).unwrap();
            }
        });
        ThreadSpawnConfiguration::default().set().expect("thread config");
        LINK.set(Mutex::new(Link { go, done })).ok().expect("core1 started twice");
    }

    /// A [`distillcw_tiny::Par2`].
    pub fn par2(job: &(dyn Fn(usize) + Sync)) {
        let link = LINK.get().expect("core1::start").lock().unwrap();
        // SAFETY: the worker is done with the job before this function returns
        let job: Job = unsafe { core::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(job) };
        link.go.send(job).unwrap();
        job(0);
        link.done.recv().unwrap();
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

/// Speed of the int8 dot products on 128-long rows: esp-dsp vs plain Rust, internal vs PSRAM.
fn bench_i8() {
    use esp_idf_svc::sys::{heap_caps_aligned_alloc, MALLOC_CAP_8BIT, MALLOC_CAP_INTERNAL, MALLOC_CAP_SPIRAM};
    let n = 128usize;
    let alloc = |caps: u32, len: usize| -> &'static mut [i8] {
        // SAFETY: a fresh 16-aligned allocation, leaked for the bench
        unsafe {
            let p = heap_caps_aligned_alloc(16, len + 16, caps | MALLOC_CAP_8BIT) as *mut i8;
            assert!(!p.is_null());
            let s = std::slice::from_raw_parts_mut(p, len + 16);
            for (i, v) in s.iter_mut().enumerate() {
                *v = (i % 7) as i8 - 3;
            }
            s
        }
    };
    let x = alloc(MALLOC_CAP_INTERNAL, n);
    let wi = alloc(MALLOC_CAP_INTERNAL, 64 * n);
    let wp = alloc(MALLOC_CAP_SPIRAM, 480 * n);
    let reps = 20000usize;
    for (name, f) in [("esp-dsp", dsp_dot_i8 as fn(&[i8], &[i8]) -> i32), ("plain", distillcw_tiny::dot_i8_plain)] {
        for (mem, w, rows) in [("internal", &wi[..], 64usize), ("PSRAM", &wp[..], 480usize)] {
            let t = Instant::now();
            let mut acc = 0i32;
            for r in 0..reps {
                let o = (r % rows) * n;
                acc = acc.wrapping_add(f(core::hint::black_box(&w[o..o + n]), core::hint::black_box(&x[..n])));
            }
            let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
            log::info!("[bench] int8 dot of 128, {name}, weights {mem}: {:.2} us a call ({:.0} cycles) ({acc})", us, us * 240.0);
        }
    }
}

fn main() {
    sys::link_patches();
    esp_idf_svc::log::EspLogger::initialize_default();
    log::info!("distillcw-cores3: stage 1, built-in clips");
    heap("boot");

    let t0 = Instant::now();
    distillcw_tiny::prof::set_clock(|| unsafe { sys::esp_timer_get_time() } as u64);
    bench_i8();
    distillcw_tiny::set_dot(dsp_dot);
    core1::start();
    distillcw_tiny::set_par2(core1::par2);
    distillcw_tiny::set_dot_i8(dsp_dot_i8);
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

    let clips: [(&str, Vec<f32>); 3] = [
        ("strong", cw("CQ CQ DE JA1ABC JA1ABC K", 25.0, 700.0, 0.7, 1.0, 30.0, 1)),
        ("weak -8 dB", cw("TEST DE W1AW 599 TU", 22.0, 820.0, 1.3, 1.0, -8.0, 2)),
        ("noise gap", {
            let mut g = cw("CQ CQ DE JA1ABC JA1ABC K", 25.0, 700.0, 0.5, 0.0, 10.0, 3);
            g.extend(cw("JA1ABC DE K1XYZ 5NN TU", 28.0, 700.0, 9.0, 1.0, 10.0, 4));
            g
        }),
    ];
    for (name, audio) in clips.iter() {
        set_internal_limit(0);
        let mut d = Decoder::new(&model, Some(4.0));
        set_internal_limit(64 * 1024);
        if name == &"strong" {
            log::info!("[model] state {} floats ({} KB)", d.state_floats(), d.state_floats() * 4 / 1024);
            heap("decoder");
        }
        let secs = audio.len() as f64 / 3200.0 + 1.5;
        let t0 = Instant::now();
        let mut worst = 0.0f64;
        let mut steps = 0;
        let silence = vec![0.0f32; 4800];
        for blk in audio.chunks(320).chain(silence.chunks(320)) {
            let t = Instant::now();
            let before = d.frames_out;
            d.push(blk);
            let dt = t.elapsed().as_secs_f64();
            if d.frames_out != before || dt > 0.05 {
                steps += 1;
                worst = worst.max(dt);
            }
            // let the idle task run (task watchdog)
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let total = t0.elapsed().as_secs_f64();
        let parts = distillcw_tiny::prof::take();
        for (n, us) in distillcw_tiny::prof::NAMES.iter().zip(parts) {
            log::info!("[prof] {name}: {n}: {:.0} ms per s of audio", us as f64 / 1000.0 / secs);
        }
        log::info!(
            "[clip] {name}: {:.1} s of audio in {:.2} s ({:.0} ms per s of audio); worst push {:.0} ms of a 480 ms chunk; {steps} steps, resets {}",
            secs,
            total,
            1000.0 * total / secs,
            1000.0 * worst,
            d.resets
        );
        log::info!("[text] {name}: {:?}", d.result());
    }
    heap("end");
    log::info!("done");
    loop {
        std::thread::sleep(std::time::Duration::from_secs(60));
    }
}
