//! distillcw-tiny against distillcw-core (ONNX Runtime) on the same audio: the same text, and
//! log-probs within 1e-3.
//!
//! Needs a model as both a streaming ONNX and a .dcwt blob of the same checkpoint:
//!
//!     python -m deepcw_distill.export runs/X/best.pt --out export/X.onnx
//!     python scripts/export_tiny.py runs/X/best.pt --out export/X.dcwt
//!
//! Pairs looked for (a missing pair is skipped with a note): st96la_c (the app's model) and
//! st120la, or DISTILLCW_TINY_PAIR="a.onnx,b.dcwt".

use std::path::{Path, PathBuf};
use std::time::Instant;

use distillcw_core::decoder::{Model as OrtModel, StreamingDecoder};
use distillcw_tiny::blob::Blob;
use distillcw_tiny::decoder::Decoder;
use distillcw_tiny::model::Model;
use distillcw_tiny::testsig::cw;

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
        (r.join("apps/distillcw/models/st96la_c_stream.onnx"), r.join("export/st96la_c.dcwt")),
        (r.join("export/st120la_stream.onnx"), r.join("export/st120la.dcwt")),
    ]
}

/// The blob, 16-aligned.
fn load_blob(p: &Path) -> Vec<u128> {
    let b = std::fs::read(p).unwrap();
    let mut w = vec![0u128; b.len().div_ceil(16)];
    // SAFETY: w has at least b.len() bytes
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), w.as_mut_ptr() as *mut u8, b.len()) };
    w
}

fn bytes(w: &[u128], len: usize) -> &[u8] {
    // SAFETY: w holds at least len bytes
    unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, len) }
}

fn par_threads(job: &(dyn Fn(usize) + Sync)) {
    std::thread::scope(|s| {
        s.spawn(|| job(1));
        job(0);
    });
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
    // the two-job split, run on two threads (as on the ESP32-S3's two cores)
    distillcw_tiny::set_par2(par_threads);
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
