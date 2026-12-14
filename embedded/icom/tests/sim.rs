//! The client against `sim::FakeRadio`, the radio side that `examples/fake_radio.rs` puts on
//! the LAN for the Wi-Fi evaluation (docs/ja/wifi_eval.md): the audio must arrive sample for
//! sample, and CI-V must give the frequency, mode and pitch the fake radio was set to.

use distillcw_icom::sim::{FakeRadio, SimConfig};
use distillcw_icom::{Client, Config, Event, Port};

struct Run {
    pcm: Vec<i16>,
    freq: Option<u64>,
    mode: Option<(u8, u8)>,
    pitch: Option<f64>,
    failed: Option<&'static str>,
    /// the transmit state as CI-V gave it: (ms, transmitting) at each change
    tx: Vec<(u64, bool)>,
}

/// A known signal that is never 0: a lost, doubled or reordered packet shows.
fn sample(n: u64) -> i16 {
    1 + ((n * 37) % 20011) as i16
}

fn simulate(radio: &mut FakeRadio, ms: u64) -> Run {
    simulate_tx(radio, ms, &|_| false)
}

/// As `simulate`, with the radio transmitting whenever `tx(ms)` says so.
fn simulate_tx(radio: &mut FakeRadio, ms: u64, tx: &dyn Fn(u64) -> bool) -> Run {
    let cfg = Config { user: radio.cfg.user.clone(), pass: radio.cfg.pass.clone(), name: "DistillCW".into() };
    let local = [40001u16, 40002, 40003];
    let mut c = Client::new(cfg, [192, 168, 1, 77], local, 0, 99);
    let mut run = Run { pcm: Vec::new(), freq: None, mode: None, pitch: None, failed: None, tx: Vec::new() };
    let (mut to_radio, mut to_client) = (Vec::new(), Vec::new());
    let mut n = 0u64;
    let mut now = 0;
    while now <= ms {
        radio.tx = tx(now);
        c.poll(now, &mut to_radio);
        for (p, b) in to_radio.drain(..) {
            if c.remote_port(p) != 0 {
                radio.handle(p, &b, now, &mut to_client);
            }
        }
        radio.poll(
            now,
            &mut |pcm: &mut [i16]| {
                for v in pcm.iter_mut() {
                    *v = sample(n);
                    n += 1;
                }
            },
            &mut to_client,
        );
        for (p, b) in to_client.drain(..) {
            c.handle(p, &b, now, [local[1], local[2]], &mut to_radio);
        }
        for e in c.take_events() {
            match e {
                Event::Audio(a) => run.pcm.extend(a),
                Event::Freq(f) => run.freq = Some(f),
                Event::Mode { mode, filter } => run.mode = Some((mode, filter)),
                Event::Pitch(p) => run.pitch = Some(p),
                Event::Tx(t) if run.tx.last().map(|x| x.1) != Some(t) => run.tx.push((now, t)),
                Event::Failed(w) => run.failed = Some(w),
                _ => {}
            }
        }
        if run.failed.is_some() {
            break;
        }
        // uneven steps, as a host loop polls
        now += 3 + now % 7;
    }
    run
}

#[test]
fn audio_bit_exact_and_civ() {
    let cfg = SimConfig { freq: 7_023_500, pitch_hz: 700.0, ..Default::default() };
    let mut radio = FakeRadio::new(cfg);
    let r = simulate(&mut radio, 30_000);
    assert_eq!(r.failed, None);
    assert_eq!(r.freq, Some(7_023_500));
    assert_eq!(r.mode, Some((0x03, 1)));
    // 700 Hz is level 170 of 255; the client reads it back to the nearest 5 Hz
    assert_eq!(r.pitch, Some(700.0));
    assert!(r.pcm.len() as f64 > 8000.0 * 29.0, "{}", r.pcm.len());
    for (k, &v) in r.pcm.iter().enumerate() {
        assert_eq!(v, sample(k as u64), "sample {k}");
    }
}

#[test]
fn pitch_levels_round_trip() {
    for hz in [300.0, 450.0, 600.0, 650.0, 800.0, 900.0] {
        let mut radio = FakeRadio::new(SimConfig { pitch_hz: hz, ..Default::default() });
        let r = simulate(&mut radio, 5_000);
        assert_eq!(r.pitch, Some(hz), "{hz}");
    }
}

#[test]
fn lost_packets_keep_the_time_base() {
    let mut radio = FakeRadio::new(SimConfig::default());
    radio.lose_every = 9;
    let r = simulate(&mut radio, 20_000);
    assert_eq!(r.failed, None);
    assert!(radio.lost > 50);
    // a lost packet is silence in its place, the rest where it was
    let mut silent = 0;
    for (k, &v) in r.pcm.iter().enumerate() {
        if v != sample(k as u64) {
            assert_eq!(v, 0, "sample {k}");
            silent += 1;
        }
    }
    // (a packet lost at the very end has no packet after it to show the gap)
    let lost = radio.lost as usize * 160;
    assert!(silent == lost || silent + 160 == lost, "{silent} silent, {lost} lost");
}

#[test]
fn wrong_password_refused() {
    let mut radio = FakeRadio::new(SimConfig { pass: "other".into(), ..Default::default() });
    let cfg = Config { user: "op".into(), pass: "secret12".into(), name: "x".into() };
    let mut c = Client::new(cfg, [10, 0, 0, 2], [1, 2, 3], 0, 5);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let mut failed = None;
    for now in (0..5000).step_by(5) {
        c.poll(now, &mut a);
        for (p, d) in a.drain(..) {
            if c.remote_port(p) != 0 {
                radio.handle(p, &d, now, &mut b);
            }
        }
        radio.poll(now, &mut |x: &mut [i16]| x.fill(0), &mut b);
        for (p, d) in b.drain(..) {
            c.handle(p, &d, now, [2, 3], &mut a);
        }
        for e in c.take_events() {
            if let Event::Failed(w) = e {
                failed = Some(w);
            }
        }
    }
    assert!(failed.is_some_and(|w| w.contains("login refused")), "{failed:?}");
}

/// Over UDP on the loopback, as the example runs it.
#[test]
fn over_udp() {
    use std::net::{Ipv4Addr, UdpSocket};
    let socks: Vec<UdpSocket> = (0..3)
        .map(|_| {
            let s = UdpSocket::bind("127.0.0.1:0").unwrap();
            s.set_nonblocking(true).unwrap();
            s
        })
        .collect();
    let mut cfg = SimConfig { freq: 14_030_000, ..Default::default() };
    for (i, s) in socks.iter().enumerate() {
        cfg.ports[i] = s.local_addr().unwrap().port();
    }
    let ctl = cfg.ports[0];
    let (user, pass) = (cfg.user.clone(), cfg.pass.clone());
    let mut radio = FakeRadio::new(cfg);
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let st = stop.clone();
    let th = std::thread::spawn(move || {
        let t0 = std::time::Instant::now();
        let mut buf = [0u8; 2048];
        let mut peers = [None; 3];
        let mut out = Vec::new();
        let mut n = 0u64;
        while !st.load(std::sync::atomic::Ordering::Relaxed) {
            let now = t0.elapsed().as_millis() as u64;
            for (i, s) in socks.iter().enumerate() {
                while let Ok((k, from)) = s.recv_from(&mut buf) {
                    peers[i] = Some(from);
                    radio.handle([Port::Control, Port::Civ, Port::Audio][i], &buf[..k], now, &mut out);
                }
            }
            radio.poll(
                now,
                &mut |x: &mut [i16]| {
                    for v in x.iter_mut() {
                        *v = sample(n);
                        n += 1;
                    }
                },
                &mut out,
            );
            for (p, b) in out.drain(..) {
                if let Some(to) = peers[p as usize] {
                    socks[p as usize].send_to(&b, to).ok();
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        radio
    });
    let mut r = distillcw_icom::net::Radio::connect(Ipv4Addr::LOCALHOST, ctl, Config { user, pass, name: "DistillCW".into() }).unwrap();
    let (mut pcm, mut freq, mut pitch) = (Vec::new(), None, None);
    let t0 = std::time::Instant::now();
    while t0.elapsed().as_secs_f64() < 3.0 {
        for e in r.poll().unwrap() {
            match e {
                Event::Audio(a) => pcm.extend(a),
                Event::Freq(f) => freq = Some(f),
                Event::Pitch(p) => pitch = Some(p),
                Event::Failed(w) => panic!("{w}"),
                _ => {}
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    r.close();
    std::thread::sleep(std::time::Duration::from_millis(50));
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let radio = th.join().unwrap();
    println!("UDP: {} samples in 3 s, {freq:?}, {pitch:?}; {:?}", pcm.len(), radio.log);
    assert_eq!(freq, Some(14_030_000));
    assert_eq!(pitch, Some(700.0));
    assert!(pcm.len() > 8000 * 2, "{}", pcm.len());
    // loopback loses nothing: the stream in order from its start
    for (k, &v) in pcm.iter().enumerate() {
        assert_eq!(v, sample(k as u64), "sample {k}");
    }
}

#[test]
fn transmit_state_follows_within_a_read() {
    // receiving, transmitting from 6.0 to 9.5 s, receiving again
    let mut radio = FakeRadio::new(SimConfig::default());
    let r = simulate_tx(&mut radio, 12_000, &|ms| (6_000..9_500).contains(&ms));
    assert!(r.failed.is_none(), "{:?}", r.failed);
    assert_eq!(r.tx.iter().map(|x| x.1).collect::<Vec<_>>(), [false, true, false], "{:?}", r.tx);
    // each change is seen within a read (100 ms) and a round trip
    assert!((6_000..6_200).contains(&r.tx[1].0), "{:?}", r.tx);
    assert!((9_500..9_700).contains(&r.tx[2].0), "{:?}", r.tx);
}
