//! The CoreS3's decode on the host: the Wi-Fi evaluation stream (`scripts/make_wifi_eval.py`,
//! 8 kHz mono 16-bit WAV) through the same resampler, lock, channel filter and int8 model as
//! the device runs it (cores3/src/radio.rs and main.rs: pitch from the radio, release and keep
//! 15 s), written as `[text] "..."` lines for `scripts/score_wifi_eval.py`. Against the
//! device's own log it shows what the board adds (lag, dropped blocks); against
//! `scripts/decode_wifi_eval.py` (float, ONNX) what int8 and the device front end cost.
//!
//!     cargo run --release -p distillcw-tiny --example decode_stream -- stream.wav [--blob export/st120la.dcwt] [--pitch 700] [--float] [--reset S] [--replay N] [--onset] [--txrx FILE] [--dial FILE] > host_int8.log
//!
//! The pitch is the receiver's CW pitch the device reads over CI-V (the fake radio's --pitch).
//! `--reset S` changes the decoder's idle reset (4 s on the device; 0: never), and `--replay N`
//! the chunks it runs again (2), for experiments. `--onset` also resets at the start of each
//! transmission (`Onset::default()`; `--onset-ratio R` changes its threshold). `--txrx FILE`
//! gives our own transmissions (`txrx.txt` from `make_wifi_eval.py --cq`: one "start end" in
//! seconds of the stream a line), as the device reads them from the radio over CI-V: the front
//! end lets go of its lock when we stop transmitting
//! (`Single::set_tx`). `--dial FILE` gives the radio's dial (`dial.txt` from `--tune`), read
//! every 0.2 s as the device reads it (`Single::dial`).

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
    {
        static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        T0.get_or_init(std::time::Instant::now);
        fn clock() -> u64 {
            T0.get().unwrap().elapsed().as_micros() as u64
        }
        distillcw_tiny::prof::set_clock(clock);
    }
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    let wav = a.get(1).filter(|s| !s.starts_with("--")).cloned().expect("usage: decode_stream STREAM.wav [--blob FILE.dcwt] [--pitch HZ] [--float]");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let blob_path = opt("--blob").map(Into::into).unwrap_or(root.join("export/st120la.dcwt"));
    let pitch: f64 = opt("--pitch").map(|s| s.parse().expect("--pitch")).unwrap_or(700.0);
    let float = a.iter().any(|x| x == "--float");
    let no_fill = a.iter().any(|x| x == "--no-fill");
    let reset: f64 = opt("--reset").map(|s| s.parse().expect("--reset")).unwrap_or(4.0);
    let replay: usize = opt("--replay").map(|s| s.parse().expect("--replay")).unwrap_or(2);
    let onset = (a.iter().any(|x| x == "--onset")).then(|| {
        let mut o = Onset::default();
        if let Some(r) = opt("--onset-ratio") {
            o.ratio = r.parse().expect("--onset-ratio");
        }
        o
    });

    // the radio's dial ("time Hz" a line, dial.txt from make_wifi_eval.py --tune), read as the
    // device reads it over CI-V: every 0.2 s; in CW the dial up moves the stations down
    let dial: Vec<(f64, f64)> = opt("--dial")
        .map(|p| {
            std::fs::read_to_string(&p)
                .unwrap_or_else(|e| panic!("{p}: {e}"))
                .lines()
                .filter_map(|l| {
                    let v: Vec<f64> = l.split_whitespace().filter_map(|w| w.parse().ok()).collect();
                    (v.len() >= 2).then(|| (v[0], v[1]))
                })
                .collect()
        })
        .unwrap_or_default();
    let (mut k_dial, mut freq, mut t_read) = (0usize, None::<f64>, -1.0);
    let txrx: Vec<(f64, f64)> = opt("--txrx")
        .map(|p| {
            std::fs::read_to_string(&p)
                .unwrap_or_else(|e| panic!("{p}: {e}"))
                .lines()
                .filter_map(|l| {
                    let v: Vec<f64> = l.split_whitespace().filter_map(|w| w.parse().ok()).collect();
                    (v.len() >= 2).then(|| (v[0], v[1]))
                })
                .collect()
        })
        .unwrap_or_default();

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
        assert!(m.quantize_attention() || m.cfg.mixer_kernel > 0);
    }

    let pcm = read_wav(&wav);
    eprintln!("{wav}: {:.1} min; {}; pitch {pitch} Hz; {}", pcm.len() as f64 / 8000.0 / 60.0, blob_path.display(), if float { "float" } else { "int8" });
    let mut dec = Decoder::new(&m, (reset > 0.0).then_some(reset));
    dec.replay_chunks = replay;
    dec.onset = onset;
    let strong_db: f64 = opt("--strong-db").map(|s| s.parse().expect("--strong-db")).unwrap_or(Config::default().strong_db);
    let mut s = Single::new(dec, Config { pitch: Some(pitch), release: 15.0, keep: 15.0, strong_db,
                                          strong_cq: !a.iter().any(|x| x == "--strong-anywhere"),
                                          window_only: !a.iter().any(|x| x == "--anywhere"),
                                          hurry_s: opt("--hurry").map(|s| s.parse().expect("--hurry")).unwrap_or(1.5),
                                          catchup_s: opt("--catchup").map(|s| s.parse().expect("--catchup")).unwrap_or(3.0),
                                          shed_s: opt("--shed").map(|s| s.parse().expect("--shed")).unwrap_or(4.0),
                                          tx_tail_s: opt("--tx-tail").map(|s| s.parse().expect("--tx-tail")).unwrap_or(1.5),
                                          reselect_s: opt("--reselect").map(|s| s.parse().expect("--reselect")).unwrap_or(3.0),
                                          keep_partner: a.iter().any(|x| x == "--partner"),
                                          strongest: a.iter().any(|x| x == "--strongest"),
                                          accumulate: a.iter().any(|x| x == "--accumulate"),
                                          decide_after_s: opt("--decide").map(|s| s.parse().expect("--decide")).unwrap_or(0.0),
                                          lead: !a.iter().any(|x| x == "--no-lead"),
                                          rx_at_pitch: a.iter().any(|x| x == "--rx-pitch"),
                                          early_keep_hz: opt("--early-keep").map(|s| s.parse().expect("--early-keep")).unwrap_or(20.0),
                                          lead_relock: a.iter().any(|x| x == "--lead-relock"),
                                          fixed: a.iter().any(|x| x == "--fixed"),
                                          partner_turnover: a.iter().any(|x| x == "--turnover"),
                                          partner_hold_s: opt("--partner-hold").map(|s| s.parse().expect("--partner-hold")).unwrap_or(0.0),
                                          bw: opt("--bw").map(|s| s.parse().expect("--bw")).unwrap_or(50.0),
                                          switch_db: opt("--switch").map(|s| s.parse().expect("--switch")).unwrap_or(Config::default().switch_db),
                                          manual: a.iter().any(|x| x == "--manual"),
                                          manual_hz: opt("--manual-hz").map(|s| s.parse().expect("--manual-hz")).unwrap_or(Config::default().manual_hz),
                                          manual_fresh: a.iter().any(|x| x == "--manual-fresh"),
                                          manual_rearm: a.iter().any(|x| x == "--manual-rearm"),
                                          manual_follow_s: opt("--follow").map(|s| s.parse().expect("--follow")).unwrap_or(0.0),
                                          ..Config::default() });
    s.mute.on = !no_fill;
    s.follow_log = Some(Vec::new());
    s.set_pitch(pitch); // a pitch away from 700 Hz widens the band searched, as on the device
    let mut rs = Resampler::new(8000.0);
    let (mut x, mut y) = (Vec::new(), Vec::<f32>::new());
    let mut line = String::new();
    let mut t_line = 0.0;
    let t0 = std::time::Instant::now();
    let tail = [0i16; 160 * 250]; // 5 s of silence: the last words come out
    let mut k_tx = 0;
    let trace = a.iter().any(|x| x == "--trace");
    let ftrace = a.iter().any(|x| x == "--ftrace");
    let mut t_f = -1.0;
    // --side N: at the start of each of our transmissions, read up to N other callers of the
    // stretch of receive before it (Single::side_decode); a [round] line at its end
    let side: usize = opt("--side").map(|s| s.parse().expect("--side")).unwrap_or(0);
    let mut tx_was = false;
    let mut round_text = String::new();
    let side_prob: f32 = opt("--side-prob").map(|s| s.parse().expect("--side-prob")).unwrap_or(distillcw_tiny::front::SIDE_MIN_PROB);
    let mut round_side: Vec<(f64, f64, Vec<u8>, Vec<String>, String)> = Vec::new();
    let mut round_at = 0.0;
    s.side_skip_locks = a.iter().any(|x| x == "--side-skip-locks");
    if let Some(m) = opt("--side-min") {
        s.side_min = m.parse().expect("--side-min");
    }
    let mut traced = (0usize, None::<i64>);
    let mut traced_det = 0usize;
    for (ip, pkt) in pcm.chunks(160).chain(tail.chunks(160)).enumerate() {
        // stream time
        let ts = ip as f64 * 160.0 / 8000.0;
        while k_tx < txrx.len() && txrx[k_tx].1 <= ts {
            k_tx += 1;
        }
        if !dial.is_empty() && ts >= t_read + 0.2 {
            t_read = ts;
            while k_dial + 1 < dial.len() && dial[k_dial + 1].0 <= ts {
                k_dial += 1;
            }
            let f = dial[k_dial].1;
            if let Some(old) = freq {
                s.dial(-(f - old));
            }
            freq = Some(f);
        }
        if !txrx.is_empty() {
            let on = k_tx < txrx.len() && txrx[k_tx].0 <= ts;
            if on && !tx_was && side > 0 {
                round_side = s.side_decode(side, side_prob);
                if a.iter().any(|x| x == "--side-debug") {
                    let (pk, lk) = s.round_seen();
                    let pk: Vec<String> = pk.iter().map(|p| format!("{:.0}:{:.1}:{}", p.0, 10.0 * p.1.log10(), p.2)).collect();
                    let lk: Vec<String> = lk.iter().map(|f| format!("{f:.0}")).collect();
                    println!("{:9.2} [seen] peaks {} locks {}", ts, pk.join(" "), lk.join(" "));
                }
                round_at = ts;
            }
            if !on && tx_was && side > 0 {
                let c: Vec<String> =
                    round_side.iter().map(|(f, p, t, _, _)| format!("{:.0}:{:.1}:{:?}", f, 10.0 * p.log10(), String::from_utf8_lossy(t))).collect();
                if a.iter().any(|x| x == "--side-debug") {
                    for x in &round_side {
                        println!("{:9.2} [sidew] {:.0} {}", ts, x.0, x.4);
                    }
                }
                let calls: Vec<String> = round_side.drain(..).flat_map(|x| x.3).collect();
                println!("{:9.2} [round] {:.2} main {:?} side {} calls {:?}", ts, round_at, std::mem::take(&mut round_text), c.join(" "), calls.join(" "));
            }
            tx_was = on;
            s.set_tx(on);
        }
        x.clear();
        x.extend(pkt.iter().map(|&v| v as f32 / 32768.0));
        rs.process(&x, &mut y);
        while y.len() >= 320 {
            let blk: Vec<f32> = y.drain(..320).collect();
            let f0 = s.mute.filled;
            s.push(&blk);
            if std::env::var_os("FILL_TRACE").is_some() && s.mute.filled != f0 {
                eprintln!("fill {:.1}", ts);
            }
        }
        // --trace: each lock and release, for analysis (scripts/score_wifi_eval.py ignores them)
        if trace {
            let now = (s.locks, s.f.map(|f| f.round() as i64));
            if now.0 != traced.0 || now.1.is_none() != traced.1.is_none() {
                match now.1 {
                    Some(f) => println!("{:9.2} [lock] {} Hz (lock {})", ts, f, now.0),
                    None => println!("{:9.2} [lock] released", ts),
                }
            }
            traced = now;
            if s.detections != traced_det {
                traced_det = s.detections;
                let pk: Vec<String> = s.last_peaks.iter().map(|p| format!("{:.0}:{:.1}", p.0, 10.0 * p.1.log10())).collect();
                println!("{:9.2} [peaks] {}", ts, pk.join(" "));
            }
        }
        for (c, _) in s.out.drain(..) {
            line.push(if c == b'\n' { '|' } else { c as char });
            if side > 0 {
                round_text.push(if c == b'\n' { '|' } else { c as char });
            }
        }
        // --ftrace: the channel's frequency every 0.5 s (is the wanted station the one decoded?)
        if ftrace && ts >= t_f + 0.5 {
            t_f = ts;
            match s.f {
                Some(f) => println!("{:9.2} [f] {:.1}", ts, f),
                None => println!("{:9.2} [f] -", ts),
            }
        }
        // a line every 10 s of stream, as the device logs
        if ts >= t_line + 10.0 {
            if !line.is_empty() {
                println!("{:9.2} [text] {:?} (lock {:?})", ts, std::mem::take(&mut line), s.f.map(|f| f.round()));
            }
            t_line = ts;
        }
    }
    if !line.is_empty() {
        println!("{:9.2} [text] {:?}", pcm.len() as f64 / 8000.0, line);
    }
    let steps = distillcw_tiny::prof::take_counts()[distillcw_tiny::prof::Part::Step as usize];
    if ftrace {
        println!("{:9.2} [stats] steps {} locks {}", pcm.len() as f64 / 8000.0, steps, s.locks);
    }
    eprintln!("{} model steps", steps);
    eprintln!(
        "{:.1} min of audio in {:.1} s; {} locks; {} resets, {} onsets, {} ends of our transmissions, {} dial moves",
        pcm.len() as f64 / 8000.0 / 60.0,
        t0.elapsed().as_secs_f64(),
        s.locks,
        s.dec.resets,
        s.dec.onsets,
        s.tx_ends,
        s.dials
    );
    eprintln!("{} moves to the other side of a QSO, {} quick captures", s.follows, s.captures);
    for (t, f, g, b) in s.follow_log.iter().flatten() {
        eprintln!("follow {t:7.2} s  {f:5.0} -> {g:5.0} Hz, read again {b:.2} s");
    }
    eprintln!("{} steps given the band's noise (receiver muted)", s.mute.filled);
}
