//! distillcw-fake-spyserver: a stand-in SpyServer with a synthetic ALL JA contest on 40 m
//! (`distillcw_skim::scene`), to try the contest skimmer, and a logger fed by it, without a radio.
//!
//!     distillcw-fake-spyserver [--listen 127.0.0.1:5555] [--seed N] [--runners 120] [--answer 0.6] [--truth FILE]
//!     distillcw-skim --spyserver 127.0.0.1:5555
//!
//! `--runners`: stations calling CQ at once; `--answer`: the share of CQs answered (80 and 0.3: a
//! quiet hour).
//!
//! It acts as an Airspy HF+ (912 kS/s, decimation 0-8) and serves one client at a time, each a
//! band of its own from the seed (the same seed: the same band), starting when it starts
//! streaming. `--truth FILE` rewrites FILE every 10 s with the band's stations so far (`R|C CALL
//! HZ SNR WPM FROM TO`: runner or caller, SNR in 2500 Hz, seconds since streaming began).
//! Ctrl-C to stop.
use std::io::Write;
use std::time::Duration;

use distillcw_skim::fake::FakeServer;
use distillcw_skim::scene::SceneConfig;

fn main() -> std::io::Result<()> {
    let mut listen = "127.0.0.1:5555".to_string();
    let mut cfg = SceneConfig::default();
    let mut truth = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut next = || args.next().expect("a value");
        match a.as_str() {
            "--listen" => listen = next(),
            "--seed" => cfg.seed = next().parse().unwrap(),
            "--runners" => cfg.runners = next().parse().unwrap(),
            "--answer" => cfg.answer = next().parse().unwrap(),
            "--truth" => truth = Some(next()),
            _ => {
                eprintln!("{}", include_str!("distillcw-fake-spyserver.rs").lines().take_while(|l| l.starts_with("//!")).map(|l| l.trim_start_matches("//!")).collect::<Vec<_>>().join("\n"));
                std::process::exit(2)
            }
        }
    }
    let srv = FakeServer::start(&listen, cfg, 0.002)?;
    eprintln!("fake spyserver (ALL JA, 40 m) on {}", srv.addr);
    loop {
        std::thread::sleep(Duration::from_secs(10));
        if let Some(p) = &truth {
            let mut f = std::fs::File::create(p)?;
            for s in srv.truth.lock().unwrap().iter() {
                writeln!(f, "{}", s.line())?;
            }
        }
    }
}
