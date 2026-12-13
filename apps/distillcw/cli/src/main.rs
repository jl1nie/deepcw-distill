//! distillcw-cli: decode a WAV file with the DeepCW skimmer engine.
//!
//!     distillcw-cli file.wav [--model models/model_stream.onnx] [--single HZ] [--no-reset]
//!
//! Prints each channel (frequency and one line per transmission, with the time in the file),
//! for channels closed during the file and those still open at the end.

use std::process::ExitCode;

use distillcw_core::{
    decoder::Model,
    engine::{Config, Engine},
    resample::Resampler,
    wav::WavReader,
};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("distillcw-cli: {e}");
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
    let mut wpm = 30.0;
    let mut snp = false; // --few
    let mut calls_path: Option<String> = None;
    let mut rounds = distillcw_core::demo::Rounds::Tx;
    let mut seed = 0u64;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = args.next(),
            "--single" => single = Some(args.next().ok_or("--single needs a frequency")?.parse::<f64>()?),
            "--no-reset" => reset = None,
            "--oracle" => oracle = true,
            "--few" => snp = true,
            "--calls" => calls_path = args.next(),
            "--seed" => seed = args.next().ok_or("--seed needs a number")?.parse()?,
            "--rounds" => rounds = args.next().ok_or("--rounds needs tx, gap or gap:SECONDS")?.parse()?,
            "--wpm" => wpm = args.next().ok_or("--wpm needs a speed")?.parse::<f64>()?,
            "--demo" => demo = Some(args.next().ok_or("--demo needs minutes")?.parse::<f64>()?),
            "-h" | "--help" => {
                println!("usage: distillcw-cli FILE.wav [--model M_stream.onnx] [--single HZ] [--no-reset]\n       distillcw-cli --demo MINUTES [--few] [--oracle] [--wpm N] [--calls ALLCALL7.TXT] [--rounds tx|gap[:S]] [--seed N]\n       (a simulated pileup worked from the skimmer's copy; --few: a few callers, worked in single mode;\n        --rounds: where the picker starts a round of calls: our transmission's end (tx, default) or\n        the first character after S seconds with none on the band (gap, 1.6 s), as a receive-only decoder)");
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
        use distillcw_core::demo;
        let path = calls_path.map(std::path::PathBuf::from).or_else(demo::find_allcall7);
        let calls = match &path {
            Some(p) => demo::load_callsigns(p)?,
            None => vec![],
        };
        eprintln!("callsigns: {}", path.as_ref().map(|p| format!("{} from {}", calls.len(), p.display())).unwrap_or("made up".into()));
        return run_demo(&model, minutes, reset, oracle, wpm, calls, snp, rounds, seed);
    }
    let wav = wav.ok_or("no input file (distillcw-cli --help)")?;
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

fn run_demo(model: &str, minutes: f64, reset: Option<f64>, oracle: bool, wpm: f64, calls: Vec<String>, few: bool, rounds: distillcw_core::demo::Rounds, seed: u64) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use distillcw_core::demo::Demo;
    let mut e = Engine::new(Model::load(model)?, Config { reset_after: reset, lo: 200.0, hi: 1200.0, ..Config::default() });
    // few: a quiet frequency worked with the single decoder
    let mut d = if few { Demo::new(seed, "XX9DX", wpm, 2.0, 4, 3, calls) } else { Demo::new(seed, "XX9DX", wpm, 6.0, 60, 10, calls) };
    d.set_rounds(rounds);
    if few && std::env::var_os("DISTILLCW_FEW_SKIMMER").is_none() {
        e.set_single_auto();
    }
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
        if std::env::var_os("DISTILLCW_TRACE").is_some() {
            let now: Vec<String> = e.channels.iter().map(|c| format!("{:.0}:{}", c.f, c.dec.text.trim())).collect();
            let air: Vec<String> = d.world.on_air(d.t()).iter().map(|x| format!("{:.0} {}", x.f, x.who)).collect();
            if (d.t() * 10.0).round() as i64 % 5 == 0 {
                eprintln!("{:6.1} ch {:?} air {:?}", d.t(), now, air);
            }
        }
        // DISTILLCW_TRUTH: every caller transmission as it starts, with the single channel's copy
        if std::env::var_os("DISTILLCW_TRUTH").is_some() {
            for x in d.world.txs.iter().filter(|x| !x.who.is_empty() && x.t0 > d.t() - 0.1 && x.t0 <= d.t()) {
                eprintln!("{}     <<< {:>8} {:5.0} Hz {:+4.0} dB  {}", mmss(x.t0), x.who, x.f, x.snr, x.text);
            }
        }
        for s in &d.op.sends[shown.min(d.op.sends.len())..] {
            let ch: Vec<String> = e.channels.iter().map(|c| format!("{:.0}:{}", c.f, c.lines.last().map(|l| l.text.trim()).unwrap_or(""))).collect();
            println!("{} >>> {:<24} [{}]", mmss(s.t), s.text, ch.join(" | "));
        }
        shown = d.op.sends.len();
    }
    let s = &d.op.stats;
    println!("{:?}", s);
    println!("picker rounds: {:?}, {} rounds, {} of our transmissions", rounds, d.op.picker.n_rounds, d.op.sends.len());
    println!("{:.0} QSO/h ({} busted) in {:.1} min, {:.1} s wall", s.qsos as f64 * 60.0 / minutes, s.busts, minutes, t0.elapsed().as_secs_f64());
    Ok(())
}

