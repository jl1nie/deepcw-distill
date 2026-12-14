//! A fake IC-705 on the LAN for the Wi-Fi evaluation (docs/ja/wifi_eval.md): it answers the
//! CoreS3 (or `listen`) as the radio's network remote would, and streams a WAV file (8 kHz
//! mono 16-bit, as `scripts/make_wifi_eval.py` writes it) in real time as the receive audio,
//! then silence. CI-V reads give the frequency, CW mode and the pitch set here.
//!
//!     cargo run --release -p distillcw-icom --example fake_radio -- stream.wav [--pitch 700] [--freq 7023000] [--lose N] [--loop] [--port 50001] [--txrx txrx.txt]
//!         [--burst MEAN_S:MAX] [--stall MEAN_S:MAX_MS] [--seed N] [--dial dial.txt]
//!
//! Wi-Fi as it is in a shack rather than on a bench: `--burst 20:50` loses, on average every
//! 20 s, a run of 1 to 50 audio packets (20 ms each) at once; `--stall 30:800` holds every
//! packet, on average every 30 s, for 50 to 800 ms and then sends them all at once (power save,
//! retries, a busy channel). Both are random but repeat with `--seed`. `--lose N` drops every
//! Nth audio packet, as before. `--dial` (dial.txt from `make_wifi_eval.py --tune`: "time Hz"
//! a line, in seconds of the file) turns the dial as the file plays: CI-V reads the frequency
//! there, as the operator turning the IC-705's dial.
//!
//! The account the device logs in with: FAKE_USER and FAKE_PASS (default op / secret12); set
//! the device's radio address to this host. The WAV starts when the device's audio stream
//! opens; a new session (the device restarted) starts it again from the beginning, so the
//! device's log lines can be matched against the manifest's scene times.

use std::net::UdpSocket;
use std::time::{Duration, Instant};

use distillcw_icom::sim::{FakeRadio, SimConfig};
use distillcw_icom::Port;

fn read_wav(path: &str) -> Vec<i16> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert!(b.len() > 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WAVE", "{path}: not a WAV file");
    let mut i = 12;
    let mut fmt = None;
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let n = u32::from_le_bytes(b[i + 4..i + 8].try_into().unwrap()) as usize;
        let body = &b[i + 8..(i + 8 + n).min(b.len())];
        if id == b"fmt " {
            let u16_at = |k: usize| u16::from_le_bytes([body[k], body[k + 1]]);
            let rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            fmt = Some((u16_at(0), u16_at(2), rate, u16_at(14)));
        } else if id == b"data" {
            let (tag, ch, rate, bits) = fmt.expect("fmt before data");
            assert!(tag == 1 && ch == 1 && rate == 8000 && bits == 16, "{path}: needs PCM 16-bit mono 8000 Hz, has tag {tag}, {ch} ch, {rate} Hz, {bits} bit");
            return body.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        }
        i += 8 + n + (n & 1);
    }
    panic!("{path}: no data");
}

/// Random but repeatable Wi-Fi trouble on the way out (xorshift, so runs repeat).
struct Link {
    rng: u64,
    burst: Option<(f64, u32)>,
    stall: Option<(f64, u64)>,
    next_burst: u64,
    next_stall: u64,
    lose_left: u32,
    stall_until: u64,
    held: Vec<(Port, Vec<u8>)>,
    lost: u64,
    bursts: u64,
    stalls: u64,
}

impl Link {
    fn new(seed: u64, burst: Option<(f64, u32)>, stall: Option<(f64, u64)>) -> Self {
        let mut l = Link { rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, burst, stall, next_burst: 0, next_stall: 0,
                           lose_left: 0, stall_until: 0, held: Vec::new(), lost: 0, bursts: 0, stalls: 0 };
        l.next_burst = l.burst.map_or(u64::MAX, |(m, _)| l.wait(m, 0));
        l.next_stall = l.stall.map_or(u64::MAX, |(m, _)| l.wait(m, 0));
        l
    }
    fn uniform(&mut self) -> f64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 11) as f64 / (1u64 << 53) as f64
    }
    /// the time of the next event, `mean_s` apart on average (exponential gaps)
    fn wait(&mut self, mean_s: f64, now: u64) -> u64 {
        now + (-(1.0 - self.uniform()).ln() * mean_s * 1000.0) as u64
    }
    /// Whether to send this packet now; held packets come back from `release`.
    fn pass(&mut self, p: Port, b: Vec<u8>, now: u64) -> Option<Vec<u8>> {
        if let Some((mean, max)) = self.burst {
            if now >= self.next_burst {
                self.lose_left = 1 + (self.uniform() * max as f64) as u32 % max.max(1);
                self.next_burst = self.wait(mean, now);
                self.bursts += 1;
            }
        }
        if let Some((mean, max)) = self.stall {
            if now >= self.next_stall {
                self.stall_until = now + 50 + (self.uniform() * max.saturating_sub(50) as f64) as u64;
                self.next_stall = self.wait(mean, self.stall_until);
                self.stalls += 1;
            }
        }
        if p == Port::Audio && self.lose_left > 0 {
            self.lose_left -= 1;
            self.lost += 1;
            return None;
        }
        if now < self.stall_until {
            self.held.push((p, b));
            return None;
        }
        Some(b)
    }
    fn release(&mut self, now: u64) -> Vec<(Port, Vec<u8>)> {
        if now >= self.stall_until { std::mem::take(&mut self.held) } else { Vec::new() }
    }
}

fn pair<A: std::str::FromStr, B: std::str::FromStr>(s: &str, what: &str) -> (A, B) {
    let (a, b) = s.split_once(':').unwrap_or_else(|| panic!("{what}: MEAN_S:MAX"));
    (a.parse().unwrap_or_else(|_| panic!("{what}")), b.parse().unwrap_or_else(|_| panic!("{what}")))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    let path = a.get(1).filter(|s| !s.starts_with("--")).cloned().expect("usage: fake_radio STREAM.wav [--pitch HZ] [--freq HZ] [--lose N] [--loop] [--port P] [--txrx FILE]");
    let pcm = read_wav(&path);
    let port: u16 = opt("--port").map(|s| s.parse().expect("--port")).unwrap_or(50001);
    let cfg = SimConfig {
        user: std::env::var("FAKE_USER").unwrap_or("op".into()),
        pass: std::env::var("FAKE_PASS").unwrap_or("secret12".into()),
        freq: opt("--freq").map(|s| s.parse().expect("--freq")).unwrap_or(7_023_000),
        pitch_hz: opt("--pitch").map(|s| s.parse().expect("--pitch")).unwrap_or(700.0),
        ports: [port, port + 1, port + 2],
        ..Default::default()
    };
    let looping = a.iter().any(|x| x == "--loop");
    // our own transmissions ("t0 t1" in seconds of the file, from make_wifi_eval.py --cq): the
    // radio answers CI-V 1C 00 with "transmitting" while the file plays inside one
    let txrx: Vec<(f64, f64)> = opt("--txrx")
        .map(|p| {
            std::fs::read_to_string(&p)
                .unwrap_or_else(|e| panic!("{p}: {e}"))
                .lines()
                .filter_map(|l| {
                    let mut w = l.split_whitespace().map(|v| v.parse::<f64>());
                    Some((w.next()?.ok()?, w.next()?.ok()?))
                })
                .collect()
        })
        .unwrap_or_default();
    println!("{path}: {:.1} min of audio; pitch {} Hz, {:.3} kHz; listening on UDP {}-{}", pcm.len() as f64 / 8000.0 / 60.0, cfg.pitch_hz, cfg.freq as f64 / 1000.0, port, port + 2);
    let socks: Vec<UdpSocket> = cfg
        .ports
        .iter()
        .map(|p| {
            let s = UdpSocket::bind(("0.0.0.0", *p)).unwrap_or_else(|e| panic!("port {p}: {e}"));
            s.set_nonblocking(true).unwrap();
            s
        })
        .collect();
    let mut radio = FakeRadio::new(cfg);
    radio.lose_every = opt("--lose").map(|s| s.parse().expect("--lose")).unwrap_or(0);
    let dial: Vec<(f64, u64)> = opt("--dial")
        .map(|p| {
            std::fs::read_to_string(&p)
                .unwrap_or_else(|e| panic!("{p}: {e}"))
                .lines()
                .filter_map(|l| {
                    let v: Vec<f64> = l.split_whitespace().filter_map(|w| w.parse().ok()).collect();
                    (v.len() >= 2).then(|| (v[0], v[1] as u64))
                })
                .collect()
        })
        .unwrap_or_default();
    let mut link = Link::new(
        opt("--seed").map(|s| s.parse().expect("--seed")).unwrap_or(705),
        opt("--burst").map(|s| pair(&s, "--burst")),
        opt("--stall").map(|s| pair(&s, "--stall")),
    );
    let t0 = Instant::now();
    let mut buf = [0u8; 2048];
    let mut peers = [None; 3];
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut session = 0;
    let mut logged = 0;
    let mut t_report = 0u64;
    loop {
        let now = t0.elapsed().as_millis() as u64;
        for (i, s) in socks.iter().enumerate() {
            while let Ok((n, from)) = s.recv_from(&mut buf) {
                if peers[i] != Some(from) {
                    println!("{:8.1} s {:?} stream from {from}", now as f64 / 1000.0, [Port::Control, Port::Civ, Port::Audio][i]);
                    peers[i] = Some(from);
                }
                radio.handle([Port::Control, Port::Civ, Port::Audio][i], &buf[..n], now, &mut out);
            }
        }
        if radio.sessions != session {
            session = radio.sessions;
            pos = 0;
        }
        let was = radio.streaming();
        radio.poll(
            now,
            &mut |x: &mut [i16]| {
                for v in x.iter_mut() {
                    if pos >= pcm.len() && looping {
                        pos = 0;
                    }
                    *v = pcm.get(pos).copied().unwrap_or(0);
                    pos += 1;
                }
            },
            &mut out,
        );
        if !dial.is_empty() {
            let at = (pos % pcm.len().max(1)) as f64 / 8000.0;
            let k = dial.partition_point(|d| d.0 <= at).max(1) - 1;
            if radio.cfg.freq != dial[k].1 {
                radio.cfg.freq = dial[k].1;
            }
        }
        if !txrx.is_empty() {
            let at = (pos % pcm.len().max(1)) as f64 / 8000.0;
            let ended = pos >= pcm.len() && !looping;
            let tx = !ended && txrx.iter().any(|&(a, b)| a <= at && at < b);
            if tx != radio.tx {
                println!("{:8.1} s {} at {at:.1} s of the file", now as f64 / 1000.0, if tx { "transmitting" } else { "receiving" });
                radio.tx = tx;
            }
        }
        for l in &radio.log[logged..] {
            println!("{:8.1} s {l}", now as f64 / 1000.0);
        }
        logged = radio.log.len();
        let mut send = link.release(now);
        for (p, b) in out.drain(..) {
            if let Some(b) = link.pass(p, b, now) {
                send.push((p, b));
            }
        }
        for (p, b) in send {
            if let Some(to) = peers[p as usize] {
                socks[p as usize].send_to(&b, to).ok();
            }
        }
        if was && now >= t_report + 10_000 {
            t_report = now;
            let at = pos.min(pcm.len()) as f64 / 8000.0;
            let end = if pos >= pcm.len() && !looping { " (the file has ended: silence)" } else { "" };
            println!("{:8.1} s playing {at:7.1} of {:.1} s; packets {} sent, {} dropped on purpose, {} in {} bursts, {} stalls{end}", now as f64 / 1000.0, pcm.len() as f64 / 8000.0, radio.sent, radio.lost, link.lost, link.bursts, link.stalls);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}
