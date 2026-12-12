//! deepcw-skim: decode a WAV file with the DeepCW skimmer engine.
//!
//!     deepcw-skim file.wav [--model models/model_stream.onnx] [--single HZ] [--no-reset]
//!
//! Prints each channel (frequency and one line per transmission, with the time in the file),
//! for channels closed during the file and those still open at the end.

use std::process::ExitCode;

use deepcw_skimmer_core::{
    decoder::Model,
    engine::{Config, Engine},
    resample::Resampler,
    wav::WavReader,
};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("deepcw-skim: {e}");
            ExitCode::FAILURE
        }
    }
}

fn mmss(t: f64) -> String {
    format!("{:02}:{:04.1}", (t / 60.0) as u64, t % 60.0)
}

fn run() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut args = std::env::args().skip(1);
    let (mut wav, mut model, mut single, mut reset, mut demo) = (None, None, None, Some(4.0), None);
    let mut oracle = false;
    let mut wpm = 25.0;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = args.next(),
            "--single" => single = Some(args.next().ok_or("--single needs a frequency")?.parse::<f64>()?),
            "--no-reset" => reset = None,
            "--oracle" => oracle = true,
            "--wpm" => wpm = args.next().ok_or("--wpm needs a speed")?.parse::<f64>()?,
            "--demo" => demo = Some(args.next().ok_or("--demo needs minutes")?.parse::<f64>()?),
            "-h" | "--help" => {
                println!("usage: deepcw-skim FILE.wav [--model M_stream.onnx] [--single HZ] [--no-reset]\n       deepcw-skim --demo MINUTES   (a simulated pileup worked from the skimmer's copy)");
                return Ok(());
            }
            _ => wav = Some(a),
        }
    }
    let model = model.unwrap_or_else(|| {
        let exe = std::env::current_exe().unwrap_or_default();
        let near = exe.parent().map(|p| p.join("models/model_stream.onnx"));
        match near {
            Some(p) if p.exists() => p.display().to_string(),
            _ => concat!(env!("CARGO_MANIFEST_DIR"), "/../models/model_stream.onnx").to_string(),
        }
    });
    if let Some(minutes) = demo {
        return run_demo(&model, minutes, reset, oracle, wpm);
    }
    let wav = wav.ok_or("no input file (deepcw-skim --help)")?;
    let mut src = WavReader::open(&wav)?;
    let mut rs = Resampler::new(src.sample_rate as f64);
    let mut e = Engine::new(Model::load(&model)?, Config { reset_after: reset, ..Config::default() });
    if let Some(f) = single {
        e.set_single(f)?;
    }
    let t0 = std::time::Instant::now();
    loop {
        let x = src.read(1.0)?;
        if x.is_empty() {
            break;
        }
        e.push(&rs.process(&x))?;
        e.wf_rows.clear(); // no display
    }
    e.flush()?;
    let wall = t0.elapsed().as_secs_f64();
    for c in &e.closed {
        println!("{} {:7.1} Hz  {}", mmss(c.t), c.f, c.text);
    }
    let mut open: Vec<_> = e.channels.iter().collect();
    open.sort_by(|a, b| a.f.partial_cmp(&b.f).unwrap());
    for ch in open {
        for (l, txt) in ch.lines.iter().zip(ch.text_lines()) {
            println!("{} {:7.1} Hz  {}", mmss(l.t), ch.f, txt);
        }
    }
    eprintln!("{:.1} s of audio in {:.2} s ({:.0}x real time)", src.duration, wall, src.duration / wall.max(1e-9));
    Ok(())
}

fn run_demo(model: &str, minutes: f64, reset: Option<f64>, oracle: bool, wpm: f64) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use deepcw_skimmer_core::demo::Demo;
    let mut e = Engine::new(Model::load(model)?, Config { reset_after: reset, lo: 200.0, hi: 1200.0, ..Config::default() });
    let mut d = Demo::new(0, "XX9DX", wpm, 6.0, 60, 10);
    let t0 = std::time::Instant::now();
    let mut shown = 0;
    while d.t() < minutes * 60.0 {
        let (rx, _) = d.audio();
        if oracle {
            d.listen_oracle();
        } else {
            e.push(&rx)?;
            e.wf_rows.clear();
            d.listen(&mut e)?;
        }
        for s in &d.op.sends[shown.min(d.op.sends.len())..] {
            println!("{} >>> {}", mmss(s.t), s.text);
        }
        shown = d.op.sends.len();
    }
    let s = &d.op.stats;
    println!("{:?}", s);
    println!("{:.0} QSO/h ({} busted) in {:.1} min, {:.1} s wall", s.qsos as f64 * 60.0 / minutes, s.busts, minutes, t0.elapsed().as_secs_f64());
    Ok(())
}
