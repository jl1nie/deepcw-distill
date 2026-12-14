//! The client against a simulated radio: the server side of the network remote as the
//! IC-705 behaves (docs/en/esp32.md), in memory with simulated time, and once over UDP on
//! the host's loopback.

use distillcw_icom::{passcode, Client, Config, Event, Port};

const USER: &str = "op";
const PASS: &str = "secret12";
const FREQ: u64 = 7_012_340;

/// The radio's side.
struct Mock {
    ids: [u32; 3],
    /// our ids as the client's packets give them
    client: [u32; 3],
    ready: [bool; 3],
    ports: [u16; 3],
    logged_in: bool,
    refuse_stream: bool,
    /// send audio only if the client pinged the audio stream lately (the IC-705 stops it
    /// about 90 s after the client's last ping; here 3 s)
    want_pings: bool,
    silent: bool,
    civ_deaf: bool,
    last_audio_ping: u64,
    civ_open: bool,
    aseq: u16,
    seq: [u16; 3],
    t_audio: u64,
    t_ping: u64,
    /// our pings the client echoed, and its own pings we got
    echoes: usize,
    their_pings: [usize; 3],
    phase: f64,
}

impl Mock {
    fn new() -> Self {
        Self {
            ids: [0x1111_0001, 0x1111_0002, 0x1111_0003],
            client: [0; 3],
            ready: [false; 3],
            ports: [50001, 50002, 50003],
            logged_in: false,
            refuse_stream: false,
            want_pings: true,
            silent: false,
            civ_deaf: false,
            last_audio_ping: 0,
            civ_open: false,
            aseq: 0,
            seq: [1; 3],
            t_audio: 0,
            t_ping: 0,
            echoes: 0,
            their_pings: [0; 3],
            phase: 0.0,
        }
    }

    fn hdr(&self, i: usize, len: usize, typ: u16, seq: u16) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&(len as u32).to_le_bytes());
        b.extend_from_slice(&typ.to_le_bytes());
        b.extend_from_slice(&seq.to_le_bytes());
        b.extend_from_slice(&self.ids[i].to_le_bytes());
        b.extend_from_slice(&self.client[i].to_le_bytes());
        b
    }

    fn tracked(&mut self, i: usize, body: &[u8]) -> Vec<u8> {
        let mut b = self.hdr(i, 0x10 + body.len(), 0, self.seq[i]);
        self.seq[i] = self.seq[i].wrapping_add(1);
        b.extend_from_slice(body);
        b
    }

    fn port_index(p: Port) -> usize {
        p as usize
    }

    /// A packet from the client; the replies go to `out`.
    fn handle(&mut self, p: Port, d: &[u8], now: u64, out: &mut Vec<(Port, Vec<u8>)>) {
        let i = Self::port_index(p);
        let len = u32::from_le_bytes(d[0..4].try_into().unwrap()) as usize;
        assert_eq!(len, d.len(), "length field");
        let typ = u16::from_le_bytes([d[4], d[5]]);
        let seq = u16::from_le_bytes([d[6], d[7]]);
        self.client[i] = u32::from_le_bytes(d[8..12].try_into().unwrap());
        match (len, typ) {
            (0x10, 0x03) => out.push((p, self.hdr(i, 0x10, 0x04, 0))),
            (0x10, 0x06) => {
                self.ready[i] = true;
                out.push((p, self.hdr(i, 0x10, 0x06, 0)));
            }
            (0x15, 0x07) => {
                if d[0x10] == 0 {
                    self.their_pings[i] += 1;
                    if i == 2 {
                        self.last_audio_ping = now;
                    }
                    let mut b = self.hdr(i, 0x15, 0x07, seq);
                    b.push(1);
                    b.extend_from_slice(&d[0x11..0x15]);
                    out.push((p, b));
                } else {
                    self.echoes += 1;
                }
            }
            (0x80, 0) if i == 0 => {
                // login: the user and password as encoded
                let ok = d[0x40..0x50] == passcode(USER) && d[0x50..0x60] == passcode(PASS);
                let tokreq = &d[0x1A..0x1C];
                let mut body = vec![0u8; 0x50];
                body[0x0A..0x0C].copy_from_slice(tokreq);
                body[0x0C..0x10].copy_from_slice(&0xCAFE_F00Du32.to_le_bytes());
                body[0x20..0x24].copy_from_slice(&(if ok { 0u32 } else { 0xFEFF_FFFF }).to_le_bytes());
                body[0x30..0x36].copy_from_slice(b"FTTH\0\0");
                let b = self.tracked(0, &body);
                out.push((p, b));
                if ok {
                    self.logged_in = true;
                    // the capabilities: one radio
                    let mut caps = vec![0u8; 0x42 - 0x10 + 0x66];
                    let r = 0x42 - 0x10;
                    caps[r + 0x07..r + 0x09].copy_from_slice(&0x1080u16.to_le_bytes());
                    caps[r + 0x10..r + 0x16].copy_from_slice(b"IC-705");
                    caps[r + 0x52] = 0xA4;
                    let b = self.tracked(0, &caps);
                    out.push((p, b));
                }
            }
            (0x40, 0) if i == 0 => {
                // token: confirm / renew / remove; the token must be ours
                assert_eq!(u32::from_le_bytes(d[0x1C..0x20].try_into().unwrap()), 0xCAFE_F00D);
            }
            (0x90, 0) if i == 0 => {
                assert!(self.logged_in);
                // the stream request: receive on, transmit off, PCM 16-bit at 8 kHz
                assert_eq!(&d[0x70..0x74], &[1, 0, 0x04, 0x00]);
                assert_eq!(u32::from_be_bytes(d[0x74..0x78].try_into().unwrap()), 8000);
                let mut st = vec![0u8; 0x40];
                if self.refuse_stream {
                    st[0x20..0x24].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
                } else {
                    st[0x32..0x34].copy_from_slice(&self.ports[1].to_be_bytes());
                    st[0x36..0x38].copy_from_slice(&self.ports[2].to_be_bytes());
                }
                let b = self.tracked(0, &st);
                out.push((p, b));
            }
            (0x16, 0) if i == 1 => {
                // CI-V open / close
                assert_eq!(d[0x10], 0xC0);
                self.civ_open = d[0x15] == 0x04;
            }
            (n, 0) if i == 1 && n > 0x15 && d[0x10] == 0xC1 && self.civ_deaf => {}
            (n, 0) if i == 1 && n > 0x15 && d[0x10] == 0xC1 => {
                assert!(self.civ_open, "a CI-V command before the open");
                let frame = &d[0x15..];
                assert_eq!(&frame[..4], &[0xFE, 0xFE, 0xA4, 0xE0]);
                // reads only
                let reply: Vec<u8> = match frame[4] {
                    0x03 => {
                        let mut f = vec![0xFE, 0xFE, 0xE0, 0xA4, 0x03];
                        let digits = format!("{FREQ:010}");
                        let dg: Vec<u8> = digits.bytes().rev().map(|c| c - b'0').collect();
                        for k in 0..5 {
                            f.push(dg[2 * k + 1] << 4 | dg[2 * k]);
                        }
                        f.push(0xFD);
                        f
                    }
                    0x04 => vec![0xFE, 0xFE, 0xE0, 0xA4, 0x04, 0x03, 0x01, 0xFD],
                    // CW pitch level 128 of 255: 600 Hz
                    0x14 if frame[5] == 0x09 => vec![0xFE, 0xFE, 0xE0, 0xA4, 0x14, 0x09, 0x01, 0x28, 0xFD],
                    // transmit state: receiving
                    0x1C if frame[5] == 0x00 => vec![0xFE, 0xFE, 0xE0, 0xA4, 0x1C, 0x00, 0x00, 0xFD],
                    c => panic!("CI-V command {c:#x}: the client may only read"),
                };
                let mut body = vec![0xC1];
                body.extend_from_slice(&(reply.len() as u16).to_le_bytes());
                body.extend_from_slice(&0u16.to_be_bytes());
                body.extend_from_slice(&reply);
                let b = self.tracked(1, &body);
                out.push((p, b));
            }
            (0x10, 0) | (0x10, 0x05) | (0x10, 0x01) => {}
            (n, t) => panic!("unexpected packet on {p:?}: len {n:#x} type {t:#x}"),
        }
    }

    /// The radio's own timers: its pings, and 20 ms audio packets of a 700 Hz tone.
    fn poll(&mut self, now: u64, out: &mut Vec<(Port, Vec<u8>)>) {
        if self.ready[0] && now >= self.t_ping + 1000 {
            self.t_ping = now;
            let mut b = self.hdr(0, 0x15, 0x07, (now / 1000) as u16);
            b.push(0);
            b.extend_from_slice(&(now as u32).to_le_bytes());
            out.push((Port::Control, b));
        }
        let pinged = !self.want_pings || now < self.last_audio_ping + 3000;
        if self.ready[2] && !self.silent && pinged && now >= self.t_audio + 20 {
            self.t_audio = now;
            let mut body = vec![0x80, 0x00];
            body.extend_from_slice(&self.aseq.to_be_bytes());
            body.extend_from_slice(&[0, 0]);
            body.extend_from_slice(&320u16.to_be_bytes());
            for _ in 0..160 {
                let v = (self.phase.sin() * 8000.0) as i16;
                self.phase += 2.0 * std::f64::consts::PI * 700.0 / 8000.0;
                body.extend_from_slice(&v.to_le_bytes());
            }
            self.aseq = self.aseq.wrapping_add(1);
            let b = self.tracked(2, &body);
            out.push((Port::Audio, b));
        }
    }
}

struct Run {
    events: Vec<Event>,
    samples: usize,
    freq: Option<u64>,
    mode: Option<(u8, u8)>,
    pitch: Option<f64>,
    failed: Option<&'static str>,
}

/// Run a session for `ms` of simulated time, 5 ms a step; `drop_every`: lose every nth
/// audio packet on the way to the client.
fn simulate(mock: &mut Mock, user: &str, ms: u64, drop_every: usize) -> Run {
    let cfg = Config { user: user.into(), pass: PASS.into(), name: "DistillCW".into() };
    let local = [40001u16, 40002, 40003];
    let mut c = Client::new(cfg, [192, 168, 1, 77], local, 0, 1234);
    let mut run = Run { events: Vec::new(), samples: 0, freq: None, mode: None, pitch: None, failed: None };
    let (mut to_radio, mut to_client) = (Vec::new(), Vec::new());
    let mut n_audio = 0usize;
    let mut now = 0;
    while now <= ms {
        c.poll(now, &mut to_radio);
        for (p, b) in to_radio.drain(..) {
            // only to ports the client knows
            if c.remote_port(p) != 0 {
                mock.handle(p, &b, now, &mut to_client);
            }
        }
        mock.poll(now, &mut to_client);
        for (p, b) in to_client.drain(..) {
            if p == Port::Audio {
                n_audio += 1;
                if drop_every > 0 && n_audio % drop_every == 0 {
                    continue;
                }
            }
            c.handle(p, &b, now, [local[1], local[2]], &mut to_radio);
        }
        for e in c.take_events() {
            match &e {
                Event::Audio(a) => run.samples += a.len(),
                Event::Freq(f) => run.freq = Some(*f),
                Event::Mode { mode, filter } => run.mode = Some((*mode, *filter)),
                Event::Pitch(p) => run.pitch = Some(*p),
                Event::Failed(w) => run.failed = Some(w),
                _ => {}
            }
            if !matches!(e, Event::Audio(_)) {
                run.events.push(e);
            }
        }
        if run.failed.is_some() {
            break;
        }
        now += 5;
    }
    c.close(&mut to_radio);
    for (p, b) in to_radio.drain(..) {
        mock.handle(p, &b, now, &mut to_client);
    }
    run
}

#[test]
fn receives_audio_and_reads_civ() {
    let mut m = Mock::new();
    let r = simulate(&mut m, USER, 120_000, 0);
    println!("{:?}; {} samples; pings: ours echoed {}, the client's {:?}", r.events, r.samples, m.echoes, m.their_pings);
    assert_eq!(r.failed, None);
    assert!(r.events.contains(&Event::LoggedIn));
    assert!(r.events.contains(&Event::Radio { name: "IC-705".into(), civ: 0xA4 }));
    assert_eq!(r.freq, Some(FREQ));
    assert_eq!(r.mode, Some((0x03, 1)));
    assert_eq!(r.pitch, Some(600.0));
    // two minutes of audio without a break (the radio wants the client's pings)
    assert!(r.samples as f64 > 8000.0 * 119.0, "{}", r.samples);
    assert!(m.echoes >= 100 && m.their_pings[2] >= 200 && m.their_pings[0] >= 200);
    assert!(!m.civ_open, "CI-V closed on the way out");
}

#[test]
fn wrong_password() {
    let mut m = Mock::new();
    let r = simulate(&mut m, "someone", 5_000, 0);
    assert_eq!(r.failed, Some("login refused: the user name or password"));
}

#[test]
fn stream_refused() {
    let mut m = Mock::new();
    m.refuse_stream = true;
    let r = simulate(&mut m, USER, 5_000, 0);
    assert!(r.failed.is_some_and(|w| w.contains("refused the stream")), "{:?}", r.failed);
}

#[test]
fn radio_holding_an_old_session() {
    let mut m = Mock::new();
    m.silent = true;
    let r = simulate(&mut m, USER, 60_000, 0);
    assert!(r.failed.is_some_and(|w| w.contains("no audio")), "{:?}", r.failed);
}

#[test]
fn civ_held_by_an_old_session() {
    let mut m = Mock::new();
    m.civ_deaf = true;
    let r = simulate(&mut m, USER, 30_000, 0);
    assert!(r.failed.is_some_and(|w| w.contains("CI-V")), "{:?}", r.failed);
}

#[test]
fn lost_packets() {
    let mut m = Mock::new();
    let r = simulate(&mut m, USER, 20_000, 7);
    assert_eq!(r.failed, None);
    // every 7th packet lost, its place filled with silence: the time base holds
    let want = 8000.0 * (20.0 - 0.6);
    assert!((r.samples as f64 - want).abs() < 8000.0 * 0.6, "{} against about {want}", r.samples);
}

/// Over UDP on the loopback: the mock on three sockets, the client through net::Radio.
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
    let mut m = Mock::new();
    for (i, s) in socks.iter().enumerate() {
        m.ports[i] = s.local_addr().unwrap().port();
    }
    let ctl = m.ports[0];
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let st = stop.clone();
    let radio = std::thread::spawn(move || {
        let t0 = std::time::Instant::now();
        let mut buf = [0u8; 2048];
        let mut peers = [None; 3];
        let mut out = Vec::new();
        while !st.load(std::sync::atomic::Ordering::Relaxed) {
            let now = t0.elapsed().as_millis() as u64;
            for (i, s) in socks.iter().enumerate() {
                while let Ok((n, from)) = s.recv_from(&mut buf) {
                    peers[i] = Some(from);
                    m.handle([Port::Control, Port::Civ, Port::Audio][i], &buf[..n], now, &mut out);
                }
            }
            m.poll(now, &mut out);
            for (p, b) in out.drain(..) {
                if let Some(to) = peers[p as usize] {
                    socks[p as usize].send_to(&b, to).ok();
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        m
    });
    let cfg = Config { user: USER.into(), pass: PASS.into(), name: "DistillCW".into() };
    let mut r = distillcw_icom::net::Radio::connect(Ipv4Addr::LOCALHOST, ctl, cfg).unwrap();
    let (mut samples, mut freq) = (0usize, None);
    let t0 = std::time::Instant::now();
    while t0.elapsed().as_secs_f64() < 3.0 {
        for e in r.poll().unwrap() {
            match e {
                Event::Audio(a) => samples += a.len(),
                Event::Freq(f) => freq = Some(f),
                Event::Failed(w) => panic!("{w}"),
                _ => {}
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    r.close();
    std::thread::sleep(std::time::Duration::from_millis(50));
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let m = radio.join().unwrap();
    println!("UDP: {samples} samples in 3 s, frequency {freq:?}");
    assert_eq!(freq, Some(FREQ));
    assert!(samples > 8000 * 2, "{samples}");
    assert!(!m.civ_open);
}
