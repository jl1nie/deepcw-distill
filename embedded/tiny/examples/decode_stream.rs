//! The CoreS3's decode on the host: the Wi-Fi evaluation stream (`scripts/make_wifi_eval.py`,
//! 8 kHz mono 16-bit WAV) through the same resampler, lock, channel filter and int8 model as
//! the device runs it (cores3/src/radio.rs and main.rs: pitch from the radio, release and keep
//! 15 s), written as `[text] "..."` lines for `scripts/score_wifi_eval.py`. Against the
//! device's own log it shows what the board adds (lag, dropped blocks); against
//! `scripts/decode_wifi_eval.py` (float, ONNX) what int8 and the device front end cost.
//!
//!     cargo run --release -p distillcw-tiny --example decode_stream -- stream.wav [--blob export/st120la.dcwt] [--pitch 700] [--float] [--reset S] [--replay N] [--onset] > host_int8.log
//!
//! The pitch is the receiver's CW pitch the device reads over CI-V (the fake radio's --pitch).
//! `--reset S` changes the decoder's idle reset (4 s on the device; 0: never), and `--replay N`
//! the chunks it runs again (2), for experiments. `--onset` also resets at the start of each
//! transmission (`Onset::default()`; `--onset-ratio R` changes its threshold).

use std::path::Path;

use distillcw_tiny::blob::Blob;
use distillcw_tiny::decoder::{Decoder, Onset};
use distillcw_tiny::front::{Config, Single};
use distillcw_tiny::model::{Model, Quant};
use distillcw_tiny::resample::Resampler;

fn read_wav(path: &str) -> Vec<i16> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert!(b.len() > 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WAVE", "{path}: not a WAV file");
    let mut i = 12;
    let mut fmt = None;
    while i + 8 <= b.len() {
        let n = u32::from_le_bytes(b[i + 4..i + 8].try_into().unwrap()) as usize;
        let body = &b[i + 8..(i + 8 + n).min(b.len())];
        match &b[i..i + 4] {
            b"fmt " => fmt = Some((u16::from_le_bytes([body[0], body[1]]), u16::from_le_bytes([body[2], body[3]]), u32::from_le_bytes(body[4..8].try_into().unwrap()), u16::from_le_bytes([body[14], body[15]]))),
            b"data" => {
                assert_eq!(fmt, Some((1, 1, 8000, 16)), "{path}: needs PCM 16-bit mono 8000 Hz");
                return body.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
            }
            _ => {}
        }
        i += 8 + n + (n & 1);
    }
    panic!("{path}: no data");
}

fn par_threads(job: &(dyn Fn(usize) + Sync)) {
    std::thread::scope(|s| {
        s.spawn(|| job(1));
        job(0);
    });
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    let wav = a.get(1).filter(|s| !s.starts_with("--")).cloned().expect("usage: decode_stream STREAM.wav [--blob FILE.dcwt] [--pitch HZ] [--float]");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let blob_path = opt("--blob").map(Into::into).unwrap_or(root.join("export/st120la.dcwt"));
    let pitch: f64 = opt("--pitch").map(|s| s.parse().expect("--pitch")).unwrap_or(700.0);
    let float = a.iter().any(|x| x == "--float");
    let reset: f64 = opt("--reset").map(|s| s.parse().expect("--reset")).unwrap_or(4.0);
    let replay: usize = opt("--replay").map(|s| s.parse().expect("--replay")).unwrap_or(2);
    let onset = (a.iter().any(|x| x == "--onset")).then(|| {
        let mut o = Onset::default();
        if let Some(r) = opt("--onset-ratio") {
            o.ratio = r.parse().expect("--onset-ratio");
        }
        o
    });

    distillcw_tiny::set_par2(par_threads);
    let b = std::fs::read(&blob_path).unwrap_or_else(|e| panic!("{}: {e} (scripts/export_tiny.py writes it)", blob_path.display()));
    let mut w = vec![0u128; b.len().div_ceil(16)];
    // SAFETY: w has at least b.len() bytes
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), w.as_mut_ptr() as *mut u8, b.len()) };
    // SAFETY: w holds b.len() bytes
    let blob = Blob::parse(unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, b.len()) }).expect("blob");
    let mut m = Model::new(&blob).expect("model");
    if !float {
        // as the firmware runs it
        m.quantize(Quant::All);
        assert!(m.quantize_attention());
    }

    let pcm = read_wav(&wav);
    eprintln!("{wav}: {:.1} min; {}; pitch {pitch} Hz; {}", pcm.len() as f64 / 8000.0 / 60.0, blob_path.display(), if float { "float" } else { "int8" });
    let mut dec = Decoder::new(&m, (reset > 0.0).then_some(reset));
    dec.replay_chunks = replay;
    dec.onset = onset;
    let mut s = Single::new(dec, Config { pitch: Some(pitch), release: 15.0, keep: 15.0, ..Config::default() });
    let mut rs = Resampler::new(8000.0);
    let (mut x, mut y) = (Vec::new(), Vec::<f32>::new());
    let mut line = String::new();
    let mut t_line = 0.0;
    let t0 = std::time::Instant::now();
    let tail = [0i16; 160 * 250]; // 5 s of silence: the last words come out
    for pkt in pcm.chunks(160).chain(tail.chunks(160)) {
        x.clear();
        x.extend(pkt.iter().map(|&v| v as f32 / 32768.0));
        rs.process(&x, &mut y);
        while y.len() >= 320 {
            let blk: Vec<f32> = y.drain(..320).collect();
            s.push(&blk);
        }
        for (c, _) in s.out.drain(..) {
            line.push(if c == b'\n' { '/' } else { c as char });
        }
        // a line every 10 s of stream, as the device logs
        if s.t() >= t_line + 10.0 {
            if !line.is_empty() {
                println!("{:9.2} [text] {:?} (lock {:?})", s.t(), std::mem::take(&mut line), s.f.map(|f| f.round()));
            }
            t_line = s.t();
        }
    }
    if !line.is_empty() {
        println!("{:9.2} [text] {:?}", s.t(), line);
    }
    eprintln!("{:.1} min of audio in {:.1} s; {} locks; {} resets, {} onsets", pcm.len() as f64 / 8000.0 / 60.0, t0.elapsed().as_secs_f64(), s.locks, s.dec.resets, s.dec.onsets);
}
