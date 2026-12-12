//! Agreement with the Python reference (scripts/make_skimmer_golden.py).
use std::path::PathBuf;

use deepcw_skimmer_core::{decoder, resample::Resampler, steer::Steer};

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}
fn f32s(name: &str) -> Vec<f32> {
    std::fs::read(data(name)).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}
fn golden() -> serde_json::Value {
    serde_json::from_reader(std::fs::File::open(data("golden.json")).unwrap()).unwrap()
}
pub fn model_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../models/model_stream.onnx")
}
fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length");
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn resampler_matches_python() {
    let g = golden();
    let blocks: Vec<usize> = g["blocks"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let x = f32s("resample_in.f32");
    let want = f32s("resample_out.f32");
    let mut rs = Resampler::new(48000.0);
    let (mut out, mut i, mut k) = (vec![], 0, 0);
    while i < x.len() {
        let n = blocks[k % blocks.len()].min(x.len() - i);
        out.extend(rs.process(&x[i..i + n]));
        i += n;
        k += 1;
    }
    let d = max_diff(&out, &want);
    println!("resampler max diff {d:e}");
    assert!(d < 1e-5);
}

#[test]
fn steer_matches_python() {
    let x = f32s("chan_in.f32");
    let want = f32s("steer_out.f32");
    let mut st = Steer::new(639.0, 25.0, 800.0);
    let out: Vec<f32> = x.chunks(320).flat_map(|b| st.process(b).0).collect();
    let d = max_diff(&out, &want);
    println!("steer max diff {d:e}");
    assert!(d < 1e-4);
}

#[test]
fn decoder_matches_python() {
    let g = golden();
    let steered = f32s("steer_out.f32");
    let model = decoder::Model::load(model_path()).unwrap();
    let mut d = decoder::StreamingDecoder::new(model, Some(4.0));
    d.record_logp = Some(vec![]);
    for b in steered.chunks(320) {
        d.push(b).unwrap();
    }
    let spec: Vec<f32> = d.spec_out.iter().flat_map(|r| r.iter().copied()).collect();
    let want_spec = f32s("spec.f32");
    let ds = max_diff(&spec, &want_spec);
    let lp: Vec<f32> = d.record_logp.as_ref().unwrap().iter().flatten().copied().collect();
    let want_lp = f32s("logp.f32");
    let dl = max_diff(&lp, &want_lp);
    println!("spec max diff {ds:e}, log-prob max diff {dl:e}, text {:?}, resets {}", d.text, d.resets);
    assert!(ds < 1e-3, "spec");
    assert!(dl < 1e-2, "log-probs");
    assert_eq!(d.text, g["text"].as_str().unwrap());
    assert_eq!(d.resets as u64, g["resets"].as_u64().unwrap());
    assert_eq!(d.frames_out, g["frames_out"].as_i64().unwrap());
}

#[test]
fn engine_matches_python() {
    use deepcw_skimmer_core::engine::{Config, Engine};
    let g = golden();
    let x = f32s("chan_in.f32");
    let model = decoder::Model::load(model_path()).unwrap();
    let mut e = Engine::new(model, Config::default());
    for b in x.chunks(1600) {
        e.push(b).unwrap();
    }
    let mut got: Vec<(f64, String)> = e.channels.iter().map(|c| (c.f, c.text_lines().join("\n"))).collect();
    got.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let want: Vec<(f64, String)> = g["engine"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| (r[0].as_f64().unwrap(), r[1].as_str().unwrap().to_string()))
        .collect();
    println!("rust   {got:?}\npython {want:?}");
    assert_eq!(got.len(), want.len(), "channel count");
    for ((fa, ta), (fb, tb)) in got.iter().zip(&want) {
        assert!((fa - fb).abs() < 0.11, "frequency {fa} vs {fb}");
        assert_eq!(ta, tb);
    }
}
