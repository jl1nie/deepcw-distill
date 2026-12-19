//! Listen to an IC-705 from the host: log in, take the receive audio for some seconds, read
//! the frequency, mode and CW pitch, write the audio to a WAV file (8 kHz mono), log out.
//!
//!     ICOM_ADDR=a.b.c.d ICOM_USER=... ICOM_PASS=... cargo run -p distillcw-icom --example listen -- SECONDS OUT.wav [--dial HZ] [--cw] [--fil N]
//!
//! `--dial HZ` sets the radio's frequency, `--cw` its mode to CW (filter 1), once CI-V answers.
//!
//! The account comes from the environment and is never printed.

use std::io::Write;
use std::time::Instant;

use distillcw_icom::net::Radio;
use distillcw_icom::{mode_name, Config, Event};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let secs: f64 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let out = a.get(2).cloned().unwrap_or("icom.wav".into());
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} not set"));
    let addr = env("ICOM_ADDR").parse().expect("ICOM_ADDR");
    let cfg = Config { user: env("ICOM_USER"), pass: env("ICOM_PASS"), name: "DistillCW".into() };
    let mut r = Radio::connect(addr, distillcw_icom::CONTROL_PORT, cfg).expect("sockets");
    if let Some(i) = a.iter().position(|x| x == "--dial") {
        let hz: u64 = a[i + 1].parse().expect("--dial HZ");
        let d = format!("{hz:010}");
        let dg: Vec<u8> = d.bytes().rev().map(|c| c - b'0').collect();
        let mut cmd = vec![0x05];
        cmd.extend((0..5).map(|k| dg[2 * k + 1] << 4 | dg[2 * k]));
        r.client.civ_command(&cmd);
    }
    if a.iter().any(|x| x == "--cw") {
        r.client.civ_command(&[0x06, 0x03, 0x01]);
    }
    // --fil N: CW with the radio's filter N (1-3; their widths are the radio's settings)
    if let Some(i) = a.iter().position(|x| x == "--fil") {
        let n: u8 = a[i + 1].parse().expect("--fil N");
        r.client.civ_command(&[0x06, 0x03, n]);
    }
    let t0 = Instant::now();
    let mut first: Option<f64> = None;
    let mut pcm: Vec<i16> = Vec::new();
    let mut last = (None, None, None);
    let mut packets = 0usize;
    loop {
        let t = t0.elapsed().as_secs_f64();
        if first.is_some_and(|f| t - f > secs) || (first.is_none() && t > 50.0) {
            break;
        }
        for e in r.poll().expect("network") {
            match e {
                Event::Audio(x) => {
                    if first.is_none() {
                        first = Some(t);
                        println!("{t:6.2} s audio arriving");
                    }
                    packets += 1;
                    pcm.extend(x);
                }
                Event::Freq(f) if last.0 != Some(f) => {
                    last.0 = Some(f);
                    println!("{t:6.2} s frequency {:.3} kHz", f as f64 / 1000.0);
                }
                Event::Mode { mode, filter } if last.1 != Some((mode, filter)) => {
                    last.1 = Some((mode, filter));
                    println!("{t:6.2} s mode {} FIL{filter}", mode_name(mode));
                }
                Event::Pitch(p) if last.2 != Some(p) => {
                    last.2 = Some(p);
                    println!("{t:6.2} s CW pitch {p} Hz");
                }
                Event::Failed(w) => {
                    println!("{t:6.2} s failed: {w}");
                    r.close();
                    std::process::exit(1);
                }
                Event::Freq(_) | Event::Mode { .. } | Event::Pitch(_) => {}
                e => println!("{t:6.2} s {e:?}"),
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    r.close();
    let span = t0.elapsed().as_secs_f64() - first.unwrap_or(0.0);
    println!(
        "{packets} audio packets, {} samples ({:.1} s of audio in {span:.1} s), {} packets lost and filled",
        pcm.len(),
        pcm.len() as f64 / 8000.0,
        r.client.audio_lost()
    );
    let mut f = std::fs::File::create(&out).expect("wav");
    let data = pcm.len() as u32 * 2;
    let mut h = Vec::new();
    h.extend_from_slice(b"RIFF");
    h.extend_from_slice(&(36 + data).to_le_bytes());
    h.extend_from_slice(b"WAVEfmt ");
    for v in [16u32, 1 | 1 << 16, 8000, 16000, 2 | 16 << 16] {
        h.extend_from_slice(&v.to_le_bytes());
    }
    h.extend_from_slice(b"data");
    h.extend_from_slice(&data.to_le_bytes());
    f.write_all(&h).unwrap();
    for s in pcm {
        f.write_all(&s.to_le_bytes()).unwrap();
    }
    println!("wrote {out}");
}
