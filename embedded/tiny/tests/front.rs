//! The single-mode front end: the channel filter against the Python reference
//! (`qsosim.Steer`, distillcw-core's test data), and the CoreS3 demo clips
//! (`scripts/make_demo_clips.py`) through lock + filter + the int8 model as the device runs it.

use std::path::{Path, PathBuf};

use distillcw_tiny::blob::Blob;
use distillcw_tiny::decoder::Decoder;
use distillcw_tiny::front::{Config, Single, Steer};
use distillcw_tiny::model::{Model, Quant};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn f32s(p: PathBuf) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

#[test]
fn steer_matches_python() {
    let d = root().join("apps/distillcw/core/tests/data");
    let x = f32s(d.join("chan_in.f32"));
    let want = f32s(d.join("steer_out.f32"));
    let mut st = Steer::new(639.0, 25.0);
    let mut out = Vec::new();
    for b in x.chunks(320) {
        st.process(b, &mut out);
    }
    let diff = out.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    println!("steer max diff {diff:e} (peak {peak})");
    assert_eq!(out.len(), want.len());
    assert!(diff < 1e-4 * peak.max(1.0));
}

fn par_threads(job: &(dyn Fn(usize) + Sync)) {
    std::thread::scope(|s| {
        s.spawn(|| job(1));
        job(0);
    });
}

#[test]
fn demo_clips() {
    let blob_path = root().join("export/st120la.dcwt");
    if !blob_path.exists() {
        eprintln!("skipped: no {}", blob_path.display());
        return;
    }
    distillcw_tiny::set_par2(par_threads);
    let b = std::fs::read(&blob_path).unwrap();
    let mut w = vec![0u128; b.len().div_ceil(16)];
    // SAFETY: w has at least b.len() bytes
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), w.as_mut_ptr() as *mut u8, b.len()) };
    // SAFETY: w holds b.len() bytes
    let blob = Blob::parse(unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, b.len()) }).unwrap();
    let mut m = Model::new(&blob).unwrap();
    m.quantize(Quant::All);
    assert!(m.quantize_attention());
    // a pause between two transmissions: the text must not run on
    {
        let mut g = distillcw_tiny::testsig::cw("CQ CQ DE JA1ABC JA1ABC K", 25.0, 700.0, 0.5, 0.0, -5.0, 3);
        g.extend(distillcw_tiny::testsig::cw("JA1ABC DE K1XYZ 5NN TU", 28.0, 700.0, 9.0, 1.0, -5.0, 4));
        let mut s = Single::new(Decoder::new(&m, Some(4.0)), Config::default());
        for blk in g.chunks(320).chain([0.0f32; 4800].chunks(320)) {
            s.push(blk);
        }
        let shown: String = s.out.iter().map(|c| if c.0 == b'\n' { '/' } else { c.0 as char }).collect();
        println!("gap: shown {shown:?} ({} locks), decoder {:?}", s.locks, s.dec.result());
        assert!(!shown.contains("KJA1ABC"), "{shown:?}");
    }
    let cases = [
        ("40m", "JA1ABC DE JH3XYZ GM TNX FER CALL UR 599 599 QTH"),
        ("15m", "VP8ABC"),
    ];
    for (name, want) in cases {
        let raw = std::fs::read(root().join(format!("embedded/cores3/clips/{name}.i16"))).unwrap();
        let x: Vec<f32> = raw.chunks(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32767.0).collect();
        let mut s = Single::new(Decoder::new(&m, Some(4.0)), Config::default());
        let mut first = None;
        let mut drained: Vec<(u8, f32)> = Vec::new();
        for blk in x.chunks(320).chain([0.0f32; 4800].chunks(320)) {
            s.push(blk);
            drained.append(&mut s.out);
            if first.is_none() {
                first = s.f.map(|f| (f, s.t()));
            }
        }
        let text = s.dec.result();
        let shown: String = drained.iter().map(|c| c.0 as char).collect();
        println!("{name}: shown {shown:?}, word gap {:.2} s", s.gap_s());
        assert_eq!(shown.split_whitespace().collect::<Vec<_>>().join(" "), text, "{name}: the screen text drops or adds spaces");
        println!("{name}: locked at {:?} ({} locks), now {:?}: {text:?}", first, s.locks, s.f);
        assert!(text.contains(want), "{name}: {text:?}");
    }
}

#[test]
fn choosing_the_station() {
    let blob_path = root().join("export/st120la.dcwt");
    if !blob_path.exists() {
        return;
    }
    distillcw_tiny::set_par2(par_threads);
    let b = std::fs::read(&blob_path).unwrap();
    let mut w = vec![0u128; b.len().div_ceil(16)];
    // SAFETY: w has at least b.len() bytes
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), w.as_mut_ptr() as *mut u8, b.len()) };
    // SAFETY: w holds b.len() bytes
    let blob = Blob::parse(unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, b.len()) }).unwrap();
    let mut m = Model::new(&blob).unwrap();
    m.quantize(Quant::All);
    assert!(m.quantize_attention());
    let raw = std::fs::read(root().join("embedded/cores3/clips/40m.i16")).unwrap();
    let x: Vec<f32> = raw.chunks(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32767.0).collect();
    // what each way of choosing ends up reading: (pitch, pin at 0 s, next at s, a touch on
    // the waterfall: (s, Hz)); the touch's answer goes in `picked`
    let picked = std::cell::Cell::new(None);
    let run = |pitch: Option<f64>, pin: Option<f64>, next_at: Option<f64>, touch: Option<(f64, f64)>| {
        let mut s = Single::new(Decoder::new(&m, Some(4.0)), Config { pitch, ..Config::default() });
        if let Some(f) = pin {
            s.pin(f);
        }
        let mut out: Vec<(u8, f32)> = Vec::new();
        let mut first = None;
        for blk in x.chunks(320).chain([0.0f32; 4800].chunks(320)) {
            s.push(blk);
            out.append(&mut s.out);
            first = first.or(s.f);
            if next_at.is_some_and(|t| (s.t() - t).abs() < 0.05) {
                s.next(30.0, 1.5);
            }
            if let Some((tt, tf)) = touch.filter(|t| (s.t() - t.0).abs() < 0.05) {
                println!("candidates at {tt} s: {:.0?}", s.candidates());
                picked.set(Some(if tf < 0.0 { s.cycle() } else { s.pick(tf, 60.0) }));
            }
        }
        let text: String = out.iter().map(|c| if c.0 == b'\n' { '/' } else { c.0 as char }).collect();
        (first.unwrap_or(0.0), s.f, text)
    };
    let (f, now, text) = run(Some(880.0), None, None, None);
    println!("pitch 880: first lock {f:.0} Hz, now {now:?}: {text:?}");
    assert!(now.is_some_and(|g| (g - 880.0).abs() < 20.0) && text.contains("JA6QRM"), "{text:?}");
    let (f, _, text) = run(None, Some(880.0), None, None);
    println!("pinned 880: {f:.0} Hz: {text:?}");
    assert!(text.contains("JA6QRM"), "{text:?}");
    let (f, now, text) = run(Some(700.0), None, Some(8.0), None);
    println!("next at 8 s: first {f:.0} Hz, now {now:?}: {text:?}");
    assert!((f - 700.0).abs() < 20.0 && now.is_some_and(|g| (g - 700.0).abs() > 50.0));
    assert!(text.split('/').nth(1).is_some_and(|t| t.contains("JA6QRM")), "{text:?}");
    // a touch 40 Hz off the 880 Hz station takes it, and it stays though 700 Hz is the pitch
    let (f, now, text) = run(Some(700.0), None, None, Some((6.0, 920.0)));
    println!("touch at 920 Hz, 6 s: first {f:.0} Hz, picked {:?}, now {now:?}: {text:?}", picked.get());
    assert!(picked.get().flatten().is_some_and(|g| (g - 880.0).abs() < 20.0));
    assert!(now.is_some_and(|g| (g - 880.0).abs() < 20.0));
    assert!(text.split('/').nth(1).is_some_and(|t| t.contains("JA6QRM")), "{text:?}");
    // a tap cycles from 700 Hz up to the 880 Hz station
    let (_, now, text) = run(Some(700.0), None, None, Some((6.0, -1.0)));
    println!("tap at 6 s: picked {:?}, now {now:?}: {text:?}", picked.get());
    assert!(picked.get().flatten().is_some_and(|g| (g - 880.0).abs() < 20.0));
    assert!(text.split('/').nth(1).is_some_and(|t| t.contains("JA6QRM")), "{text:?}");
    // a touch where no station is takes nothing
    let (_, now, _) = run(Some(700.0), None, None, Some((6.0, 1040.0)));
    println!("touch at 1040 Hz: picked {:?}, now {now:?}", picked.get());
    assert!(picked.get() == Some(None) && now.is_some_and(|g| (g - 700.0).abs() < 20.0));
}
