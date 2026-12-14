//! The radio's side of the network remote, as an IC-705 behaves (docs/en/esp32.md), for
//! feeding known audio to a client: the CoreS3 on the LAN (`examples/fake_radio.rs`, the Wi-Fi
//! evaluation in docs/ja/wifi_eval.md) or [`crate::Client`] in tests.
//!
//! Sans-IO like the client: [`FakeRadio::handle`] takes a packet and appends the replies,
//! [`FakeRadio::poll`] runs the radio's timers (its pings, and a 20 ms audio packet whenever
//! the stream is open, with samples from the caller). It answers what the client asks
//! (login, stream request, CI-V reads of frequency, mode, CW pitch and transmit state) and ignores the rest,
//! where `tests/mock.rs` asserts on every byte; a client that comes back after a reset starts
//! a new session.

use crate::{passcode, Port};

/// What the radio says about itself.
pub struct SimConfig {
    pub user: String,
    pub pass: String,
    /// the frequency CI-V reports, Hz
    pub freq: u64,
    /// the mode CI-V reports (Icom's code: 0x03 CW) and its filter (1-3)
    pub mode: u8,
    pub filter: u8,
    /// the CW pitch CI-V reports, Hz (300-900, in the radio's 256 steps)
    pub pitch_hz: f64,
    /// the control, CI-V and audio ports the radio listens on (told to the client)
    pub ports: [u16; 3],
}

impl Default for SimConfig {
    fn default() -> Self {
        Self { user: "op".into(), pass: "secret12".into(), freq: 7_012_000, mode: 0x03, filter: 1, pitch_hz: 700.0, ports: [50001, 50002, 50003] }
    }
}

/// Samples per audio packet (20 ms at 8 kHz).
pub const PACKET: usize = 160;

pub struct FakeRadio {
    pub cfg: SimConfig,
    ids: [u32; 3],
    client: [u32; 3],
    ready: [bool; 3],
    logged_in: bool,
    streaming: bool,
    civ_open: bool,
    last_audio_ping: u64,
    aseq: u16,
    seq: [u16; 3],
    t_audio: Option<u64>,
    t_ping: u64,
    /// audio packets sent, and those dropped on purpose (`lose_every`)
    pub sent: u64,
    pub lost: u64,
    /// drop every nth audio packet (0: none), as Wi-Fi loses them
    pub lose_every: u64,
    /// how many sessions the client has opened (a reset starts a new one)
    pub sessions: u32,
    pub log: Vec<String>,
    /// transmitting: what CI-V 1C 00 reports (the caller sets it; the audio it sends while
    /// transmitting is its own to choose, as the radio mutes its receiver)
    pub tx: bool,
}

fn bcd(v: u32) -> u8 {
    ((v / 10 % 10) << 4 | v % 10) as u8
}

impl FakeRadio {
    pub fn new(cfg: SimConfig) -> Self {
        Self {
            cfg,
            ids: [0x7050_0001, 0x7050_0002, 0x7050_0003],
            client: [0; 3],
            ready: [false; 3],
            logged_in: false,
            streaming: false,
            civ_open: false,
            last_audio_ping: 0,
            aseq: 0,
            seq: [1; 3],
            t_audio: None,
            t_ping: 0,
            sent: 0,
            lost: 0,
            lose_every: 0,
            sessions: 0,
            log: Vec::new(),
            tx: false,
        }
    }

    /// The audio stream is open (the client logged in and asked for it).
    pub fn streaming(&self) -> bool {
        self.streaming && self.ready[2]
    }

    fn hdr(&self, i: usize, len: usize, typ: u16, seq: u16) -> Vec<u8> {
        let mut b = Vec::with_capacity(len);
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

    /// The CW pitch as CI-V gives it: a level 0-255 for 300-900 Hz, in 4 BCD digits.
    fn pitch_level(&self) -> [u8; 2] {
        let lv = ((self.cfg.pitch_hz - 300.0) * 255.0 / 600.0).round().clamp(0.0, 255.0) as u32;
        [bcd(lv / 100), bcd(lv % 100)]
    }

    /// A packet from the client on `p`; the replies go to `out`.
    pub fn handle(&mut self, p: Port, d: &[u8], now: u64, out: &mut Vec<(Port, Vec<u8>)>) {
        if d.len() < 0x10 {
            return;
        }
        let i = p as usize;
        let len = u32::from_le_bytes(d[0..4].try_into().unwrap()) as usize;
        if len != d.len() {
            return;
        }
        let typ = u16::from_le_bytes([d[4], d[5]]);
        let seq = u16::from_le_bytes([d[6], d[7]]);
        self.client[i] = u32::from_le_bytes(d[8..12].try_into().unwrap());
        match (len, typ) {
            (0x10, 0x03) => {
                // are you there: a new connection on this port
                if i == 0 {
                    self.logged_in = false;
                    self.streaming = false;
                    self.ready = [false; 3];
                    self.civ_open = false;
                    self.t_audio = None;
                    self.sessions += 1;
                    self.log.push(format!("session {} from a client", self.sessions));
                }
                self.ready[i] = false;
                self.seq[i] = 1;
                out.push((p, self.hdr(i, 0x10, 0x04, 0)));
            }
            (0x10, 0x06) => {
                self.ready[i] = true;
                if i == 2 {
                    self.last_audio_ping = now;
                }
                out.push((p, self.hdr(i, 0x10, 0x06, 0)));
            }
            (0x10, 0x05) => {
                // disconnect
                if i == 0 {
                    self.log.push("the client logged out".into());
                    self.streaming = false;
                    self.logged_in = false;
                }
                self.ready[i] = false;
            }
            (0x15, 0x07) => {
                if d[0x10] == 0 {
                    if i == 2 {
                        self.last_audio_ping = now;
                    }
                    let mut b = self.hdr(i, 0x15, 0x07, seq);
                    b.push(1);
                    b.extend_from_slice(&d[0x11..0x15]);
                    out.push((p, b));
                }
            }
            (0x80, 0) if i == 0 => {
                let ok = d[0x40..0x50] == passcode(&self.cfg.user) && d[0x50..0x60] == passcode(&self.cfg.pass);
                let mut body = vec![0u8; 0x50];
                body[0x0A..0x0C].copy_from_slice(&d[0x1A..0x1C]);
                body[0x0C..0x10].copy_from_slice(&0x7050_F00Du32.to_le_bytes());
                body[0x20..0x24].copy_from_slice(&(if ok { 0u32 } else { 0xFEFF_FFFF }).to_le_bytes());
                body[0x30..0x36].copy_from_slice(b"FTTH\0\0");
                let b = self.tracked(0, &body);
                out.push((p, b));
                self.log.push(if ok { "logged in".into() } else { "login refused".into() });
                if ok {
                    self.logged_in = true;
                    let mut caps = vec![0u8; 0x42 - 0x10 + 0x66];
                    let r = 0x42 - 0x10;
                    caps[r + 0x07..r + 0x09].copy_from_slice(&0x1080u16.to_le_bytes());
                    caps[r + 0x10..r + 0x16].copy_from_slice(b"IC-705");
                    caps[r + 0x52] = 0xA4;
                    let b = self.tracked(0, &caps);
                    out.push((p, b));
                }
            }
            (0x90, 0) if i == 0 && self.logged_in => {
                let mut st = vec![0u8; 0x40];
                st[0x32..0x34].copy_from_slice(&self.cfg.ports[1].to_be_bytes());
                st[0x36..0x38].copy_from_slice(&self.cfg.ports[2].to_be_bytes());
                let b = self.tracked(0, &st);
                out.push((p, b));
                self.streaming = true;
                self.log.push("audio stream opened".into());
            }
            (0x16, 0) if i == 1 => self.civ_open = d[0x15] == 0x04,
            (n, 0) if i == 1 && n > 0x15 && d[0x10] == 0xC1 => {
                let f = &d[0x15..];
                if f.len() < 6 || f[0] != 0xFE || f[1] != 0xFE {
                    return;
                }
                let (to, from) = (f[3], f[2]);
                let mut reply = vec![0xFE, 0xFE, to, from];
                match f[4] {
                    0x03 => {
                        reply.push(0x03);
                        let dg: Vec<u8> = format!("{:010}", self.cfg.freq).bytes().rev().map(|c| c - b'0').collect();
                        reply.extend((0..5).map(|k| dg[2 * k + 1] << 4 | dg[2 * k]));
                    }
                    0x04 => reply.extend_from_slice(&[0x04, self.cfg.mode, self.cfg.filter]),
                    0x14 if f[5] == 0x09 => {
                        reply.extend_from_slice(&[0x14, 0x09]);
                        reply.extend_from_slice(&self.pitch_level());
                    }
                    0x1C if f[5] == 0x00 => reply.extend_from_slice(&[0x1C, 0x00, self.tx as u8]),
                    // anything else (and every write): NG, the radio stays as it is
                    _ => reply.push(0xFA),
                }
                reply.push(0xFD);
                let mut body = vec![0xC1];
                body.extend_from_slice(&(reply.len() as u16).to_le_bytes());
                body.extend_from_slice(&0u16.to_be_bytes());
                body.extend_from_slice(&reply);
                let b = self.tracked(1, &body);
                out.push((p, b));
            }
            _ => {}
        }
    }

    /// The radio's timers at `now` (ms): its pings once a second, and the audio packets due,
    /// one per 20 ms of `now` (late polls catch up; a stall over 0.2 s resyncs). `fill` writes
    /// each packet's 160 samples.
    pub fn poll(&mut self, now: u64, fill: &mut dyn FnMut(&mut [i16]), out: &mut Vec<(Port, Vec<u8>)>) {
        if self.ready[0] && now >= self.t_ping + 1000 {
            self.t_ping = now;
            let mut b = self.hdr(0, 0x15, 0x07, (now / 1000) as u16);
            b.push(0);
            b.extend_from_slice(&(now as u32).to_le_bytes());
            out.push((Port::Control, b));
        }
        // the IC-705 stops the audio about 90 s after the client's last ping on it
        if !self.streaming() || now > self.last_audio_ping + 90_000 {
            self.t_audio = None;
            return;
        }
        let mut t = *self.t_audio.get_or_insert(now);
        if now > t + 200 {
            t = now;
        }
        let mut pcm = [0i16; PACKET];
        while t + 20 <= now {
            t += 20;
            fill(&mut pcm);
            self.sent += 1;
            let seq = self.aseq;
            self.aseq = self.aseq.wrapping_add(1);
            if self.lose_every > 0 && self.sent % self.lose_every == 0 {
                self.lost += 1;
                continue;
            }
            let mut body = Vec::with_capacity(8 + 2 * PACKET);
            body.extend_from_slice(&[0x80, 0x00]);
            body.extend_from_slice(&seq.to_be_bytes());
            body.extend_from_slice(&[0, 0]);
            body.extend_from_slice(&((2 * PACKET) as u16).to_be_bytes());
            for v in pcm {
                body.extend_from_slice(&v.to_le_bytes());
            }
            let b = self.tracked(2, &body);
            out.push((Port::Audio, b));
        }
        self.t_audio = Some(t);
    }
}
