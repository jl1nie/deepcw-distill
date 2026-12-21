//! Agreement with the Python reference (scripts/make_distillcw_golden.py).
use std::path::PathBuf;

use distillcw_core::{decoder, resample::Resampler, steer::Steer};

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}
fn f32s(name: &str) -> Vec<f32> {
    std::fs::read(data(name)).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}
fn golden() -> serde_json::Value {
    serde_json::from_reader(std::fs::File::open(data("golden.json")).unwrap()).unwrap()
}
/// The app's model, in float32 (the Python reference's numbers): H0b's .dcwt, or with the `ort`
/// feature its *_stream.onnx; DISTILLCW_MODEL=path runs the tests on another file.
pub fn model_path() -> PathBuf {
    let own = if cfg!(feature = "ort") { "../models/model_stream.onnx" } else { "../../../models/s3/h0/h0.dcwt" };
    std::env::var_os("DISTILLCW_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(own))
}
fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length");
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn resampler_matches_python() {
    let g = golden();
    let blocks: Vec<usize> = g["blocks"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    for (fs, inp, outp) in [(48000.0, "resample_in.f32", "resample_out.f32"), (8000.0, "resample8_in.f32", "resample8_out.f32")] {
        let x = f32s(inp);
        let want = f32s(outp);
        let mut rs = Resampler::new(fs);
        let (mut out, mut i, mut k) = (vec![], 0, 0);
        while i < x.len() {
            let n = blocks[k % blocks.len()].min(x.len() - i);
            out.extend(rs.process(&x[i..i + n]));
            i += n;
            k += 1;
        }
        assert_eq!(out.len(), want.len(), "{fs}");
        let d = max_diff(&out, &want);
        println!("resampler {fs} Hz max diff {d:e}");
        assert!(d < 1e-5, "{fs}");
    }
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
    use distillcw_core::engine::{Config, Engine};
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

/// Single mode, automatic: a station keys up at 900 Hz; the engine locks onto it, copies it,
/// and lets go once it has been quiet for more than 5 s.
#[test]
fn single_mode_locks_and_releases() {
    use distillcw_core::demo::{envelope, Keying, Rng};
    use distillcw_core::engine::{Config, Engine};
    let model = decoder::Model::load(model_path()).unwrap();
    let mut e = Engine::new(model, Config { lo: 300.0, hi: 1200.0, ..Config::default() });
    e.set_single_auto();
    let fs = distillcw_core::FS as f64;
    let mut r = Rng::new(3);
    let (env, _) = envelope(&mut r, "CQ CQ DE JA1ABC JA1ABC K", &Keying::exact(22.0));
    let n = (30.0 * fs) as usize;
    let start = (2.0 * fs) as usize;
    let x: Vec<f32> = (0..n)
        .map(|i| {
            let s = if i >= start && i - start < env.len() { env[i - start] } else { 0.0 };
            let t = i as f64 / fs;
            r.normal() as f32 + 0.6 * s * (2.0 * std::f64::consts::PI * 900.0 * t).sin() as f32
        })
        .collect();
    let end_s = 2.0 + env.len() as f64 / fs;
    let mut locked_at = None;
    for (k, b) in x.chunks(320).enumerate() {
        e.push(b).unwrap();
        let t = (k + 1) as f64 * 0.1;
        if locked_at.is_none() && !e.channels.is_empty() {
            locked_at = Some((t, e.channels[0].f));
        }
        if t > end_s + 7.0 {
            assert!(e.channels.is_empty(), "still locked {:.1} s after the station stopped", t - end_s);
        }
        if t < end_s {
            assert!(e.channels.len() <= 1);
        }
    }
    let (t, f) = locked_at.expect("never locked");
    println!("locked at {t:.1} s on {f:.1} Hz; copy: {:?}", e.closed.last().map(|c| &c.text));
    assert!((f - 900.0).abs() < 15.0);
    assert!(e.closed.last().is_some_and(|c| c.text.contains("JA1ABC")));
}

/// Copy quality, Single (automatic) against Skimmer: stations one at a time at random pitches
/// and levels; character error rate per transmission. Run by name:
/// cargo test --release -p distillcw-core --test golden single_vs_skimmer -- --ignored --nocapture
#[test]
#[ignore]
fn single_vs_skimmer() {
    use distillcw_core::demo::{callsign, edit_distance, envelope, Keying, Rng};
    use distillcw_core::engine::{Config, Engine, Line};
    use std::collections::HashMap;
    let fs = distillcw_core::FS as f64;
    let mut r = Rng::new(11);
    // (t0, t1, f, text)
    let mut txs = vec![];
    let mut x: Vec<f32> = vec![];
    let mut t = 2.0;
    for k in 0..40 {
        let call = callsign(&mut r);
        let text = match k % 3 {
            0 => format!("CQ CQ DE {call} {call} K"),
            1 => format!("{call} {call}"),
            _ => format!("TU 5NN {call}"),
        };
        let wpm = r.uniform(18.0, 32.0);
        let (env, _) = envelope(&mut r, &text, &Keying::exact(wpm));
        let f = r.uniform(320.0, 1150.0);
        let amp = r.uniform(0.25, 1.0) as f32;
        let i0 = (t * fs) as usize;
        let need = i0 + env.len() + (8.0 * fs) as usize;
        x.resize(need, 0.0);
        for (i, &v) in env.iter().enumerate() {
            let tt = (i0 + i) as f64 / fs;
            x[i0 + i] += amp * v * (2.0 * std::f64::consts::PI * f * tt).sin() as f32;
        }
        let t1 = t + env.len() as f64 / fs;
        txs.push((t, t1, f, text, amp));
        t = t1 + r.uniform(4.0, 7.0);
    }
    x.truncate((t * fs) as usize);
    for v in x.iter_mut() {
        *v += r.normal() as f32;
    }
    // DISTILLCW_DUMP=dir writes the audio and the truth, to decode it with other decoders
    if let Some(d) = std::env::var_os("DISTILLCW_DUMP").map(PathBuf::from) {
        let raw: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(d.join("audio.f32"), raw).unwrap();
        let truth: Vec<String> = txs.iter().map(|(t0, t1, f, text, _)| format!("{t0}\t{t1}\t{f}\t{text}")).collect();
        std::fs::write(d.join("truth.tsv"), truth.join("\n")).unwrap();
    }
    let model = decoder::Model::load(model_path()).unwrap();
    for single in [false, true] {
        // skimmer: channels never close (so each transmission's channel can be found afterwards)
        let mut e = Engine::new(model.clone(), Config { lo: 300.0, hi: 1200.0, close_after: 1e9, max_channels: 200, ..Config::default() });
        if single {
            e.set_single_auto();
        }
        // every channel's lines, with the channel's frequency
        let mut lines: HashMap<u64, (f64, Vec<Line>)> = HashMap::new();
        for b in x.chunks(320) {
            e.push(b).unwrap();
            for ch in &e.channels {
                lines.insert(ch.id, (ch.f, ch.lines.clone()));
            }
        }
        e.flush().unwrap();
        for ch in &e.channels {
            lines.insert(ch.id, (ch.f, ch.lines.clone()));
        }
        let (mut errs, mut n) = (0, 0);
        let (mut missed, mut nm) = (0, 0);
        for (t0, t1, f, text, amp) in &txs {
            let mut got: Vec<&Line> = lines
                .values()
                .filter(|(cf, _)| (cf - f).abs() <= 30.0)
                .flat_map(|(_, ls)| ls.iter())
                .filter(|l| l.t >= t0 - 1.0 && l.t <= t1 + 1.0)
                .collect();
            got.sort_by(|a, b| a.t.total_cmp(&b.t));
            let got: String = got.iter().map(|l| l.text.replace(' ', "")).collect();
            let want = text.replace(' ', "");
            let d = edit_distance(&got, &want);
            errs += d;
            n += want.len();
            if got.is_empty() {
                missed += 1;
            } else {
                nm += want.len();
            }
            // SNR in 2500 Hz: tone power amp^2/2 over noise of unit variance spread over 1600 Hz
            let snr = 10.0 * ((*amp as f64).powi(2) / 2.0 / (2500.0 / 1600.0)).log10();
            if d > 0 {
                println!("{} {:5.1} {:4.0} Hz {:+5.1} dB  {:<32} | {}", if single { "single " } else { "skimmer" }, t0, f, snr, text, got);
            }
        }
        let errs_copied: usize = errs - (n - nm);
        println!(
            "== {}: CER {:.1}% ({errs}/{n}); {missed} of {} transmissions not copied at all; CER of the rest {:.1}%\n",
            if single { "single" } else { "skimmer" },
            100.0 * errs as f64 / n as f64,
            txs.len(),
            100.0 * errs_copied as f64 / nm.max(1) as f64
        );
    }
}
