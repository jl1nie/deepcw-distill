//! A stand-in SpyServer with the synthetic ALL JA band on 40 m (`distillcw_skim::fake`), to try
//! the skimmer live without a radio:
//!
//! ```text
//! cargo run --release -p distillcw-skim --example fake_spyserver -- [--listen ADDR] [--seed N] [--runners N] [--truth FILE]
//! cargo run --release -p distillcw-skim -- --spyserver 127.0.0.1:5555
//! ```
//!
//! `--truth FILE` rewrites FILE every 10 s with the band's stations so far (`R|C CALL HZ SNR WPM
//! FROM TO`, seconds since the client started streaming). Ctrl-C to stop.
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
            "--truth" => truth = Some(next()),
            _ => panic!("unknown option {a}"),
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
