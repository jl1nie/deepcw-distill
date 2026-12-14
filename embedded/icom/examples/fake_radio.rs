//! A fake IC-705 on the LAN for the Wi-Fi evaluation (docs/ja/wifi_eval.md): it answers the
//! CoreS3 (or `listen`) as the radio's network remote would, and streams a WAV file (8 kHz
//! mono 16-bit, as `scripts/make_wifi_eval.py` writes it) in real time as the receive audio,
//! then silence. CI-V reads give the frequency, CW mode and the pitch set here.
//!
//!     cargo run --release -p distillcw-icom --example fake_radio -- stream.wav [--pitch 700] [--freq 7023000] [--lose N] [--loop] [--port 50001] [--txrx txrx.txt]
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
        for (p, b) in out.drain(..) {
            if let Some(to) = peers[p as usize] {
                socks[p as usize].send_to(&b, to).ok();
            }
        }
        if was && now >= t_report + 10_000 {
            t_report = now;
            let at = pos.min(pcm.len()) as f64 / 8000.0;
            let end = if pos >= pcm.len() && !looping { " (the file has ended: silence)" } else { "" };
            println!("{:8.1} s playing {at:7.1} of {:.1} s; packets {} sent, {} dropped on purpose{end}", now as f64 / 1000.0, pcm.len() as f64 / 8000.0, radio.sent, radio.lost);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}
