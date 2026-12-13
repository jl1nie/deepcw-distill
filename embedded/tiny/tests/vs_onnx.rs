//! distillcw-tiny against distillcw-core (ONNX Runtime) on the same audio: the same text, and
//! log-probs within 1e-3.
//!
//! Needs a model as both a streaming ONNX and a .dcwt blob of the same checkpoint:
//!
//!     python -m deepcw_distill.export runs/X/best.pt --out export/X.onnx
//!     python scripts/export_tiny.py runs/X/best.pt --out export/X.dcwt
//!
//! Pairs looked for (a missing pair is skipped with a note): st96la_c (the app's model) and
//! st120la_75k, or DISTILLCW_TINY_PAIR="a.onnx,b.dcwt".

use std::path::{Path, PathBuf};
use std::time::Instant;

use distillcw_core::decoder::{Model as OrtModel, StreamingDecoder};
use distillcw_tiny::blob::Blob;
use distillcw_tiny::decoder::Decoder;
use distillcw_tiny::model::Model;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn pairs() -> Vec<(PathBuf, PathBuf)> {
    if let Ok(p) = std::env::var("DISTILLCW_TINY_PAIR") {
        let (a, b) = p.split_once(',').expect("DISTILLCW_TINY_PAIR=a.onnx,b.dcwt");
        return vec![(a.into(), b.into())];
    }
    let r = root();
    vec![
        (r.join("apps/distillcw/models/model_stream.onnx"), r.join("export/st96la_c.dcwt")),
        (r.join("export/st120la_75k_stream.onnx"), r.join("export/st120la_75k.dcwt")),
    ]
}

/// The blob, 4-aligned.
fn load_blob(p: &Path) -> Vec<u32> {
    let b = std::fs::read(p).unwrap();
    let mut w = vec![0u32; b.len().div_ceil(4)];
    // SAFETY: w has at least b.len() bytes
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), w.as_mut_ptr() as *mut u8, b.len()) };
    w
}

fn bytes(w: &[u32], len: usize) -> &[u8] {
    // SAFETY: w holds at least len bytes
    unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, len) }
}

/// Deterministic CW: `text` at `wpm` and `f` Hz, `lead` s of noise before, `snr_db` against
/// noise in 2500 Hz (the training definition, signal power averaged while keyed).
fn cw(text: &str, wpm: f64, f: f64, lead: f64, tail: f64, snr_db: f64, seed: u64) -> Vec<f32> {
    const MORSE: &[(char, &str)] = &[
        ('A', ".-"), ('B', "-..."), ('C', "-.-."), ('D', "-.."), ('E', "."), ('F', "..-."), ('G', "--."),
        ('H', "...."), ('I', ".."), ('J', ".---"), ('K', "-.-"), ('L', ".-.."), ('M', "--"), ('N', "-."),
        ('O', "---"), ('P', ".--."), ('Q', "--.-"), ('R', ".-."), ('S', "..."), ('T', "-"), ('U', "..-"),
        ('V', "...-"), ('W', ".--"), ('X', "-..-"), ('Y', "-.--"), ('Z', "--.."), ('0', "-----"),
        ('1', ".----"), ('2', "..---"), ('3', "...--"), ('4', "....-"), ('5', "....."), ('6', "-...."),
        ('7', "--..."), ('8', "---.."), ('9', "----."), ('/', "-..-."), ('?', "..--.."),
    ];
    let fs = 3200.0;
    let unit = 1.2 / wpm;
    let mut key: Vec<bool> = vec![];
    let add = |on: bool, units: f64, key: &mut Vec<bool>| {
        for _ in 0..(units * unit * fs).round() as usize {
            key.push(on);
        }
    };
    add(false, lead / unit, &mut key);
    for (wi, word) in text.split(' ').enumerate() {
        if wi > 0 {
            add(false, 7.0, &mut key);
        }
        for (ci, c) in word.chars().enumerate() {
            if ci > 0 {
                add(false, 3.0, &mut key);
            }
            let code = MORSE.iter().find(|(k, _)| *k == c).unwrap().1;
            for (ei, e) in code.chars().enumerate() {
                if ei > 0 {
                    add(false, 1.0, &mut key);
                }
                add(true, if e == '.' { 1.0 } else { 3.0 }, &mut key);
            }
        }
    }
    add(false, tail / unit, &mut key);
    // 5 ms raised-cosine edges
    let edge = (0.005 * fs) as usize;
    let mut env = vec![0.0f64; key.len()];
    let mut a = 0.0f64;
    for (i, &k) in key.iter().enumerate() {
        a = if k { (a + 1.0 / edge as f64).min(1.0) } else { (a - 1.0 / edge as f64).max(0.0) };
        env[i] = 0.5 - 0.5 * (std::f64::consts::PI * a).cos();
    }
    // noise power in 2500 Hz for a unit-amplitude tone (power 0.5)
    let sigma = (0.5 / 10f64.powf(snr_db / 10.0) * (fs / 2.0) / 2500.0).sqrt();
    let mut s = seed;
    let mut gauss = || {
        let mut u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (u1, u2) = (u(), u());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    };
    env.iter()
        .enumerate()
        .map(|(i, e)| (0.3 * (e * (2.0 * std::f64::consts::PI * f * i as f64 / fs).sin() + sigma * gauss())) as f32)
        .collect()
}

fn clips() -> Vec<(&'static str, Vec<f32>)> {
    // a pileup through the app's channel filter (distillcw-core's test data)
    let chan = std::fs::read(root().join("apps/distillcw/core/tests/data/steer_out.f32")).unwrap();
    let chan: Vec<f32> = chan.chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let mut gap = cw("CQ CQ DE JA1ABC JA1ABC K", 25.0, 700.0, 0.5, 0.0, 10.0, 3);
    gap.extend(cw("JA1ABC DE K1XYZ 5NN TU", 28.0, 700.0, 9.0, 1.0, 10.0, 4)); // 9 s of noise: a reset
    vec![
        ("strong", cw("CQ CQ DE JA1ABC JA1ABC K", 25.0, 700.0, 0.7, 1.0, 30.0, 1)),
        ("weak -8 dB", cw("TEST DE W1AW 599 TU", 22.0, 820.0, 1.3, 1.0, -8.0, 2)),
        ("noise gap", gap),
        ("pileup channel", chan),
    ]
}

#[test]
fn same_text_and_logp_as_onnx() {
    let mut ran = 0;
    for (onnx, blob_path) in pairs() {
        if !onnx.exists() || !blob_path.exists() {
            eprintln!("skip: {} / {} not found", onnx.display(), blob_path.display());
            continue;
        }
        ran += 1;
        let raw = std::fs::read(&blob_path).unwrap();
        let words = load_blob(&blob_path);
        let blob = Blob::parse(bytes(&words, raw.len())).unwrap();
        let model = Model::new(&blob).unwrap();
        let ort = OrtModel::load(&onnx).unwrap();
        for (name, audio) in clips() {
            let mut a = StreamingDecoder::new(ort.clone(), Some(4.0));
            a.record_logp = Some(vec![]);
            let mut b = Decoder::new(&model, Some(4.0));
            b.record_logp = Some(vec![]);
            let t0 = Instant::now();
            for blk in audio.chunks(320) {
                a.push(blk).unwrap();
            }
            a.flush().unwrap();
            let ta = t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            for blk in audio.chunks(320) {
                b.push(blk);
            }
            b.flush();
            let tb = t0.elapsed().as_secs_f64();
            let la: Vec<f32> = a.record_logp.take().unwrap().concat();
            let lb = b.record_logp.take().unwrap();
            assert_eq!(la.len(), lb.len(), "{name}: rows");
            let diff = la.iter().zip(&lb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            let secs = (audio.len() as f64 / 3200.0) + 1.5;
            eprintln!(
                "{} {name:15} diff {diff:.2e}  resets {}/{}  ort {:.1} ms/s  tiny {:.1} ms/s  state {} floats\n    {:?}",
                blob_path.file_name().unwrap().to_string_lossy(),
                a.resets,
                b.resets,
                1000.0 * ta / secs,
                1000.0 * tb / secs,
                b.state_floats(),
                b.result()
            );
            assert!(diff < 1e-3, "{name}: log-probs differ by {diff}");
            assert_eq!(a.result(), b.result(), "{name}: text");
            assert_eq!(a.resets, b.resets, "{name}: resets");
        }
    }
    if ran == 0 {
        eprintln!("no model pair found: nothing compared");
    }
}
