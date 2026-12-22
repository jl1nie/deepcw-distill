//! distillcw-cli: decode a WAV file with the DeepCW skimmer engine.
//!
//!     distillcw-cli file.wav [--model x.dcwt] [--float] [--single HZ] [--no-reset]
//!
//! The model is H0b's .dcwt (`models/s3/h0/h0.dcwt`), run in int8 as the app does; `--float`
//! runs it in float32. A `*_stream.onnx` needs the `ort` feature.
//!
//! Prints each channel (frequency and one line per transmission, with the time in the file),
//! for channels closed during the file and those still open at the end.

use std::process::ExitCode;

mod score;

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
    let mut float = false;
    let mut score = false;
    let mut crowd = distillcw_core::demo::Crowd::off();
    let mut shortcut: Option<f32> = None;
    let mut theta: Option<f32> = None;
    let mut legacy_pitch = false;
    let (mut span, mut on_frac, mut callers): (Option<f64>, Option<f64>, Option<usize>) = (None, None, None);
    // detector / channel settings (default: the engine's)
    let mut tune = Config::default();
    // the radio's IF filter (pitch, -6 dB width): sets the band and channel count after all flags
    let mut filter: Option<(f64, f64)> = None;
    let mut single_auto = false;
    let mut contest = false;
    let mut rate: Option<f64> = None;
    // the demo's call; the app's default is JL1NIE (ui::DEFAULT_MY_CALL), the CLI keeps XX9DX so
    // that the figures in the documents come back
    let mut my = String::from("XX9DX");
    // wideband: raw interleaved f32 IQ at FS centred on CENTRE, worked between LO and HI (Hz)
    let mut iq: Option<String> = None;
    let (mut iq_fs, mut iq_centre, mut iq_span, mut threads) = (114_000u32, 7_030_000f64, (7_000_000f64, 7_060_000f64), 4usize);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = args.next(),
            "--float" => float = true,
            "--single" => single = Some(args.next().ok_or("--single needs a frequency")?.parse::<f64>()?),
            "--no-reset" => reset = None,
            // as the app's Single button on live audio: lock onto whoever sends, follow over by over
            "--single-auto" => single_auto = true,
            // the demo as an ARRL DX CW run from Japan (core/src/contest.rs; DISTILLCW_CONTEST
            // sets its assumptions)
            "--contest" => contest = true,
            "--rate" => rate = Some(args.next().ok_or("--rate needs callers a minute")?.parse()?),
            "--my" => my = distillcw_core::ui::my_call(&args.next().ok_or("--my needs a call")?),
            "--oracle" => oracle = true,
            "--few" => snp = true,
            "--calls" => calls_path = args.next(),
            "--score" => score = true,
            "--crowd" => crowd.hz = args.next().ok_or("--crowd needs Hz")?.parse()?,
            "--crowd-conf" => crowd.conf = args.next().ok_or("--crowd-conf needs 0..1")?.parse()?,
            "--crowd-once" => crowd.twice = false,
            "--prefer-clear" => crowd.prefer_clear = true,
            "--reliable-first" => crowd.reliable_first = true,
            "--no-twice" => crowd.twice_ok = false,
            "--conf-first" => crowd.conf_first = true,
            "--no-late" => crowd.late_after = Some(2.0),
            "--theta" => theta = Some(args.next().ok_or("--theta needs 0..1")?.parse()?),
            "--shortcut" => shortcut = Some(args.next().ok_or("--shortcut needs 0..1")?.parse()?),
            "--pitch" => legacy_pitch = args.next().ok_or("--pitch needs real or legacy")? == "legacy",
            "--span" => span = Some(args.next().ok_or("--span needs Hz")?.parse()?),
            "--on-frac" => on_frac = Some(args.next().ok_or("--on-frac needs 0..1")?.parse()?),
            "--callers" => callers = Some(args.next().ok_or("--callers needs a number")?.parse()?),
            "--thresh" => tune.thresh_db = args.next().ok_or("--thresh needs dB")?.parse()?,
            "--max-ch" => tune.max_channels = args.next().ok_or("--max-ch needs a number")?.parse()?,
            "--bw" => tune.bw = args.next().ok_or("--bw needs Hz")?.parse()?,
            "--close-after" => tune.close_after = args.next().ok_or("--close-after needs seconds")?.parse()?,
            "--filter" => {
                let p: f64 = args.next().ok_or("--filter needs PITCH WIDTH")?.parse()?;
                let w: f64 = args.next().ok_or("--filter needs PITCH WIDTH")?.parse()?;
                filter = Some((p, w));
            }
            "--band" => {
                tune.lo = args.next().ok_or("--band needs LO HI")?.parse()?;
                tune.hi = args.next().ok_or("--band needs LO HI")?.parse()?;
            }
            "--seed" => seed = args.next().ok_or("--seed needs a number")?.parse()?,
            "--rounds" => rounds = args.next().ok_or("--rounds needs tx, gap or gap:SECONDS")?.parse()?,
            "--wpm" => wpm = args.next().ok_or("--wpm needs a speed")?.parse::<f64>()?,
            "--iq" => iq = Some(args.next().ok_or("--iq needs a file")?),
            "--iq-fs" => iq_fs = args.next().ok_or("--iq-fs needs Hz")?.parse()?,
            "--iq-centre" => iq_centre = args.next().ok_or("--iq-centre needs Hz")?.parse()?,
            "--iq-span" => {
                iq_span.0 = args.next().ok_or("--iq-span needs LO HI")?.parse()?;
                iq_span.1 = args.next().ok_or("--iq-span needs LO HI")?.parse()?;
            }
            "--threads" => threads = args.next().ok_or("--threads needs a number")?.parse()?,
            "--demo" => demo = Some(args.next().ok_or("--demo needs minutes")?.parse::<f64>()?),
            "-h" | "--help" => {
                println!("usage: distillcw-cli FILE.wav [--model M.dcwt] [--float] [--single HZ | --single-auto] [--no-reset]\n       distillcw-cli --demo MINUTES [--my CALL] [--contest] [--rate PER_MIN] [--few] [--oracle] [--wpm N] [--calls ALLCALL7.TXT] [--rounds tx|gap[:S]] [--seed N]\n       [--score] [--pitch real|legacy] [--span HZ] [--on-frac F] [--callers N]\n       [--crowd HZ] [--crowd-conf C] [--crowd-once] [--prefer-clear] [--reliable-first] [--no-twice] [--conf-first] [--no-late] [--shortcut CONF]\n       [--thresh DB] [--max-ch N] [--bw HZ] [--close-after S] [--band LO HI] [--filter PITCH WIDTH]   (--score: the copy against the truth)\n       (a simulated pileup worked from the skimmer's copy; --few: a few callers, worked in single mode;\n        --rounds: where the picker starts a round of calls: our transmission's end (tx, default) or\n        the first character after S seconds with none on the band (gap, 1.6 s), as a receive-only decoder)");
                return Ok(());
            }
            _ => wav = Some(a),
        }
    }
    if let Some((p, w)) = filter {
        (tune.lo, tune.hi, tune.max_channels) = distillcw_core::engine::filter_band(p, w, tune.bw);
        eprintln!("filter {w:.0} Hz at {p:.0} Hz: band {:.0}-{:.0} Hz, {} channels at most", tune.lo, tune.hi, tune.max_channels);
    }
    let model = model.unwrap_or_else(|| {
        let exe = std::env::current_exe().unwrap_or_default();
        let near = exe.parent().map(|p| p.join("models/h0.dcwt"));
        match near {
            Some(p) if p.exists() => p.display().to_string(),
            _ => concat!(env!("CARGO_MANIFEST_DIR"), "/../../../models/s3/h0/h0.dcwt").to_string(),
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
        return run_demo((&model, float), &my, contest, rate, minutes, reset, oracle, wpm, calls, snp || contest, rounds, seed, score, tune, (legacy_pitch, span, on_frac, callers), crowd, shortcut, theta);
    }
    if let Some(path) = iq {
        return run_iq((&model, float), &path, iq_fs, iq_centre, iq_span, threads, Config { reset_after: reset, ..tune });
    }
    let wav = wav.ok_or("no input file (distillcw-cli --help)")?;
    let mut src = WavReader::open(&wav)?;
    let mut rs = Resampler::new(src.sample_rate as f64);
    let mut e = Engine::new(Model::load_as(&model, float)?, Config { reset_after: reset, ..tune });
    if let Some(f) = single {
        e.set_single(f)?;
    } else if single_auto {
        e.cfg.single_switch = Some(1.2);
        e.set_single_auto();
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

/// Every signal of a recorded IQ stream (raw interleaved little-endian f32), by `distillcw_core::wide`.
fn run_iq((model, float): (&str, bool), path: &str, fs: u32, centre: f64, span: (f64, f64), threads: usize, cfg: Config) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use distillcw_core::wide::Wide;
    use num_complex::Complex32;
    use std::io::Read;
    let mut w = Wide::new(Model::load_as(model, float)?, cfg, fs, centre, span.0, span.1)?;
    eprintln!(
        "{} sub-bands {:.1} Hz apart (M {}, K {}, {:.0} Hz each), {:.3}-{:.3} MHz, {threads} threads",
        w.subs.len(), w.plan.spacing, w.plan.m, w.plan.k, w.plan.sub_rate,
        w.subs.first().unwrap().centre_hz / 1e6, w.subs.last().unwrap().centre_hz / 1e6
    );
    // DISTILLCW_WIDE_DUMP=HZ: the audio of the sub-band holding HZ, to wide_HZ.wav
    let dump: Option<f64> = std::env::var("DISTILLCW_WIDE_DUMP").ok().and_then(|v| v.parse().ok());
    if let Some(hz) = dump {
        if let Some(s) = w.subs.iter_mut().min_by(|a, b| (a.centre_hz - hz).abs().total_cmp(&(b.centre_hz - hz).abs())) {
            s.dump = Some(vec![]);
        }
    }
    let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut raw = vec![0u8; fs as usize * 8 / 10];
    let t0 = std::time::Instant::now();
    let mut n = 0usize;
    loop {
        let mut got = 0;
        while got < raw.len() {
            let k = f.read(&mut raw[got..])?;
            if k == 0 {
                break;
            }
            got += k;
        }
        let x: Vec<Complex32> = raw[..got - got % 8]
            .chunks_exact(8)
            .map(|c| Complex32::new(f32::from_le_bytes(c[..4].try_into().unwrap()), f32::from_le_bytes(c[4..].try_into().unwrap())))
            .collect();
        if x.is_empty() {
            break;
        }
        n += x.len();
        w.push(&x, threads)?;
        if got < raw.len() {
            break;
        }
    }
    w.flush(threads)?;
    let wall = t0.elapsed().as_secs_f64();
    for (t, hz, text) in w.lines() {
        println!("{} {:10.1} Hz  {}", mmss(t), hz, text);
    }
    for s in w.subs.iter().filter(|s| s.dump.is_some()) {
        let spec = hound::WavSpec { channels: 1, sample_rate: distillcw_core::FS as u32, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
        let name = format!("wide_{:.0}.wav", s.centre_hz);
        let mut wr = hound::WavWriter::create(&name, spec)?;
        for v in s.dump.as_ref().unwrap() {
            wr.write_sample(*v)?;
        }
        wr.finalize()?;
        eprintln!("sub-band at {:.1} Hz (audio {:.0} Hz there) in {name}", s.centre_hz, distillcw_core::wide::AUDIO_CENTRE);
    }
    let secs = n as f64 / fs as f64;
    eprintln!("{secs:.1} s of IQ in {wall:.2} s ({:.1}x real time)", secs / wall.max(1e-9));
    Ok(())
}

fn run_demo((model, float): (&str, bool), my: &str, contest: bool, rate: Option<f64>, minutes: f64, reset: Option<f64>, oracle: bool, wpm: f64, calls: Vec<String>, few: bool, rounds: distillcw_core::demo::Rounds, seed: u64, score: bool, tune: Config, pitch: (bool, Option<f64>, Option<f64>, Option<usize>), crowd: distillcw_core::demo::Crowd, shortcut: Option<f32>, theta: Option<f32>) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use distillcw_core::demo::Demo;
    use distillcw_core::demo::Pitch;
    let mut p = if pitch.0 { Pitch::legacy() } else if few { Pitch::single() } else { Pitch::pileup() };
    p.span = pitch.1.unwrap_or(p.span);
    p.on_frac = pitch.2.unwrap_or(p.on_frac);
    let (lo, hi) = p.band();
    eprintln!("callers' pitch: {p:?}, band {lo:.0}-{hi:.0} Hz");
    let mut e = Engine::new(Model::load_as(model, float)?, Config { reset_after: reset, lo, hi, ..tune });
    // few: a quiet frequency worked with the single decoder
    let max = pitch.3.unwrap_or(if few { 3 } else { 10 });
    let mut d = if contest {
        // a run: two stations waiting at the start, then `rate` a minute (default 4, as the GUI)
        let c = distillcw_core::contest::Contest::from_env();
        eprintln!("contest: {c:?}");
        Demo::with_contest(seed, my, wpm, rate.unwrap_or(4.0), 2, max, calls, p, Some(c))
    } else if few {
        Demo::new(seed, my, wpm, rate.unwrap_or(2.0), 4, max, calls, p)
    } else {
        Demo::new(seed, my, wpm, rate.unwrap_or(6.0), 60, max, calls, p)
    };
    d.set_rounds(rounds);
    d.op.picker.crowd = crowd;
    d.op.shortcut = shortcut;
    d.op.picker.theta = if few { distillcw_core::demo::Picker::THETA_SINGLE } else { distillcw_core::demo::Picker::THETA_PILEUP };
    if let Some(th) = theta {
        d.op.picker.theta = th;
    }
    if score {
        d.copied = Some(vec![]);
    }
    let mut truth: Vec<score::Sent> = vec![];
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
        if score {
            let t = d.t();
            for x in d.world.txs.iter().filter(|x| !x.who.is_empty() && x.t1 > t - 0.1 && x.t1 <= t) {
                let words: Vec<(String, f64)> = x.text.split_whitespace().map(String::from).zip(x.word_ends.iter().copied()).collect();
                let cut = x.text.split_whitespace().nth(words.len()).map(String::from);
                truth.push(score::Sent { who: x.who.clone(), f: x.f, snr: x.snr, t0: x.t0, t1: x.t1, words, cut });
            }
        }
        for s in &d.op.sends[shown.min(d.op.sends.len())..] {
            let ch: Vec<String> = e.channels.iter().map(|c| format!("{:.0}:{}", c.f, c.lines.last().map(|l| l.text.trim()).unwrap_or(""))).collect();
            println!("{} >>> {:<24} [{}]", mmss(s.t), s.text, ch.join(" | "));
        }
        shown = d.op.sends.len();
    }
    if let Some(c) = &d.copied {
        let sends: Vec<(f64, f64)> = d.op.sends.iter().map(|s| (s.t, s.t1)).collect();
        score::report(c, &truth, my, &sends);
    }
    if std::env::var_os("DISTILLCW_TIME").is_some() {
        for (k, (n, secs)) in &d.op.time_by {
            println!("TIME {k} {n} {secs:.1}");
        }
    }
    if std::env::var_os("DISTILLCW_CORR").is_some() {
        for c in &d.op.corrections {
            println!(
                "CORR {} {:<9} -> {:<9} {}{} who {:<9} heard [{}]",
                mmss(c.t),
                c.from,
                c.to,
                if c.needless { "NEEDLESS " } else { "" },
                if c.unread { "unread " } else { "" },
                c.who.as_deref().unwrap_or("-"),
                c.heard
            );
        }
    }
    for q in d.op.log.iter().filter(|q| !q.ok) {
        println!("BUST {} logged {:<10} sent {:<10} answered by {:<10} at {:.0} Hz", mmss(q.t), q.call, q.sent, q.answered.as_deref().unwrap_or("-"), q.f);
    }
    for q in d.op.log.iter().filter(|q| q.ok && !q.exch_ok) {
        println!("EXCH {} logged {:<10} {:<3} at {:.0} Hz", mmss(q.t), q.call, q.exch, q.f);
    }
    let s = &d.op.stats;
    println!("{:?}", s);
    println!("picker rounds: {:?}, {} rounds, {} of our transmissions", rounds, d.op.picker.n_rounds, d.op.sends.len());
    if contest {
        // a QSO counts with the call and the state both right, and not a dupe
        let valid = d.op.log.iter().filter(|q| q.ok && q.exch_ok && !q.dupe).count();
        println!(
            "{:.0} valid QSO/h ({} logged right, {} busted, {} wrong state, {} dupes, {} ST?, {} lost on the state) in {:.1} min, {:.1} s wall",
            valid as f64 * 60.0 / minutes, s.qsos, s.busts, s.exch_wrong, s.dupes, s.st_asks, s.exch_lost, minutes, t0.elapsed().as_secs_f64()
        );
    }
    println!("{:.0} QSO/h ({} busted) in {:.1} min, {:.1} s wall", s.qsos as f64 * 60.0 / minutes, s.busts, minutes, t0.elapsed().as_secs_f64());
    Ok(())
}

