//! A receive-only client of Icom's network remote (the IC-705 over LAN / WLAN), written for
//! DistillCW under the MIT license.
//!
//! The protocol is the one the radio speaks to wfview and Icom's RS-BA1: three UDP streams,
//! control (the radio's port 50001), CI-V and audio (their ports in the radio's status
//! packet). Every packet starts with a 16-byte little-endian header: length, type, sequence,
//! sender id, receiver id. This client logs in, asks for the receive audio as 16-bit mono PCM
//! at 8 kHz, and reads the frequency and mode over CI-V once a second. It never transmits:
//! no TX audio, and the only CI-V commands it sends are reads.
//!
//! [`Client`] holds the protocol and no sockets: packets go in with [`Client::handle`] and
//! out of [`Client::poll`], time is given in ms. [`net::Radio`] drives it over UDP sockets
//! (std; also on esp-idf).
//!
//! What the radio needs, measured on an IC-705 (docs/en/esp32.md): pings of our own every
//! 500 ms on the control and audio streams, or it stops the audio after about 90 s; on the
//! CI-V stream it sends nothing of its own after the open, so the first read goes right
//! after it. A client that went away without logging out leaves the radio holding its
//! session: the next login gets no audio, so a session with no audio 45 s after it started
//! is given up and started again.

pub mod net;
pub mod sim;

/// The three streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Port {
    Control = 0,
    Civ = 1,
    Audio = 2,
}

pub const PORTS: [Port; 3] = [Port::Control, Port::Civ, Port::Audio];

/// The radio's control port.
pub const CONTROL_PORT: u16 = 50001;
/// The receive audio's rate, Hz.
pub const AUDIO_RATE: u32 = 8000;

pub struct Config {
    pub user: String,
    pub pass: String,
    /// our name, as the radio shows it (at most 16 bytes)
    pub name: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// logged in; the radio's name for the connection
    LoggedIn,
    /// the radio: its name and CI-V address
    Radio { name: String, civ: u8 },
    /// receive audio, 8 kHz mono
    Audio(Vec<i16>),
    /// CI-V: the operating frequency, Hz
    Freq(u64),
    /// CI-V: the mode (Icom's code: 0x03 CW, 0x07 CW-R, 0x01 USB, ...) and filter (1-3)
    Mode { mode: u8, filter: u8 },
    /// CI-V: the CW pitch, Hz (300-900)
    Pitch(f64),
    /// CI-V: the radio is transmitting (true) or receiving (false), read with 1C 00
    /// every 100 ms; sent on every answer, so a change shows within about 0.1 s
    Tx(bool),
    /// CI-V: the radio accepted (true, FB) or refused (false, FA) a command
    CivAck(bool),
    /// the session cannot go on: the reason; start a new client
    Failed(&'static str),
}

/// A mode's name.
pub fn mode_name(mode: u8) -> &'static str {
    match mode {
        0x00 => "LSB",
        0x01 => "USB",
        0x02 => "AM",
        0x03 => "CW",
        0x04 => "RTTY",
        0x05 => "FM",
        0x07 => "CW-R",
        0x08 => "RTTY-R",
        0x17 => "DV",
        _ => "?",
    }
}

// packet types (header offset 4)
const T_DATA: u16 = 0x00;
const T_RETRANSMIT: u16 = 0x01;
const T_ARE_YOU_THERE: u16 = 0x03;
const T_I_AM_HERE: u16 = 0x04;
const T_DISCONNECT: u16 = 0x05;
const T_READY: u16 = 0x06;
const T_PING: u16 = 0x07;

const PING_LEN: usize = 0x15;
const LOGIN_RESPONSE_LEN: usize = 0x60;
const TOKEN_LEN: usize = 0x40;
const STATUS_LEN: usize = 0x50;
const CONNINFO_LEN: usize = 0x90;
/// the capabilities packet: a 0x42-byte head, then one 0x66-byte record per radio
const CAPS_HEAD: usize = 0x42;
const CAPS_REC: usize = 0x66;

/// The login error code for a wrong user name or password.
const LOGIN_REFUSED: u32 = 0xFEFF_FFFF;

/// Our address in the radio's eyes: the low two bytes of our IP and our port.
pub fn stream_id(ip: [u8; 4], port: u16) -> u32 {
    (ip[2] as u32) << 24 | (ip[3] as u32) << 16 | port as u32
}

fn header(len: usize, typ: u16, seq: u16, from: u32, to: u32) -> Vec<u8> {
    let mut b = Vec::with_capacity(len);
    b.extend_from_slice(&(len as u32).to_le_bytes());
    b.extend_from_slice(&typ.to_le_bytes());
    b.extend_from_slice(&seq.to_le_bytes());
    b.extend_from_slice(&from.to_le_bytes());
    b.extend_from_slice(&to.to_le_bytes());
    b
}

fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}
fn be16(b: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([b[at], b[at + 1]])
}
fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

/// The radio's obfuscation of the user name and password (a fixed substitution by position).
pub fn passcode(s: &str) -> [u8; 16] {
    const TABLE: [u8; 95] = [
        0x47, 0x5d, 0x4c, 0x42, 0x66, 0x20, 0x23, 0x46, 0x4e, 0x57, 0x45, 0x3d, 0x67, 0x76, 0x60, 0x41, 0x62, 0x39, 0x59, 0x2d, 0x68, 0x7e, 0x7c,
        0x65, 0x7d, 0x49, 0x29, 0x72, 0x73, 0x78, 0x21, 0x6e, 0x5a, 0x5e, 0x4a, 0x3e, 0x71, 0x2c, 0x2a, 0x54, 0x3c, 0x3a, 0x63, 0x4f, 0x43, 0x75,
        0x27, 0x79, 0x5b, 0x35, 0x70, 0x48, 0x6b, 0x56, 0x6f, 0x34, 0x32, 0x6c, 0x30, 0x61, 0x6d, 0x7b, 0x2f, 0x4b, 0x64, 0x38, 0x2b, 0x2e, 0x50,
        0x40, 0x3f, 0x55, 0x33, 0x37, 0x25, 0x77, 0x24, 0x26, 0x74, 0x6a, 0x28, 0x53, 0x4d, 0x69, 0x22, 0x5c, 0x44, 0x31, 0x36, 0x58, 0x3b, 0x7a,
        0x51, 0x5f, 0x52,
    ];
    let mut out = [0u8; 16];
    for (i, &c) in s.as_bytes().iter().take(16).enumerate() {
        let mut p = c as usize + i;
        if p > 126 {
            p = 32 + p % 127;
        }
        // the table covers 32..=126; anything else maps to 0
        out[i] = if (32..32 + TABLE.len()).contains(&p) { TABLE[p - 32] } else { 0 };
    }
    out
}

fn bcd(x: u8) -> u8 {
    (x >> 4) * 10 + (x & 0xF)
}

/// CI-V's frequency: 10 BCD digits, two a byte, least significant byte first.
pub fn bcd_freq(b: &[u8]) -> u64 {
    b.iter().take(5).rev().fold(0u64, |f, &x| f * 100 + (x >> 4) as u64 * 10 + (x & 0xF) as u64)
}

/// The CI-V frames in a byte stream: (to, from, command and data), between FE FE and FD.
pub fn civ_frames(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(a) = data[i..].windows(2).position(|w| w == [0xFE, 0xFE]).map(|a| a + i) {
        let Some(e) = data[a..].iter().position(|&x| x == 0xFD).map(|e| e + a) else { break };
        out.push(&data[a + 2..e]);
        i = e + 1;
    }
    out
}

/// One stream's bookkeeping.
struct Stream {
    port: Port,
    /// our id and the radio's
    me: u32,
    radio: u32,
    /// the radio's port (0: not known yet)
    remote_port: u16,
    seq: u16,
    ping_seq: u16,
    here: bool,
    ready: bool,
    t_hello: u64,
    t_ping: u64,
    t_idle: u64,
    /// the highest tracked sequence seen from the radio, and the missing ones with how many
    /// times they were asked for (control only)
    rx_hi: Option<u16>,
    missing: Vec<(u16, u8)>,
    t_retx: u64,
}

impl Stream {
    fn new(port: Port, me: u32, remote_port: u16) -> Self {
        Self {
            port,
            me,
            radio: 0,
            remote_port,
            seq: 1,
            ping_seq: 0,
            here: false,
            ready: false,
            t_hello: 0,
            t_ping: 0,
            t_idle: 0,
            rx_hi: None,
            missing: Vec::new(),
            t_retx: 0,
        }
    }

    fn control(&self, typ: u16, seq: u16, out: &mut Vec<(Port, Vec<u8>)>) {
        out.push((self.port, header(0x10, typ, seq, self.me, self.radio)));
    }

    /// A tracked packet: the stream's sequence in its header, then `body`.
    fn tracked(&mut self, body: &[u8], out: &mut Vec<(Port, Vec<u8>)>) {
        let mut b = header(0x10 + body.len(), T_DATA, self.seq, self.me, self.radio);
        b.extend_from_slice(body);
        self.seq = self.seq.wrapping_add(1);
        out.push((self.port, b));
    }

    fn ping(&self, now_ms: u64, out: &mut Vec<(Port, Vec<u8>)>) {
        let mut b = header(PING_LEN, T_PING, self.ping_seq, self.me, self.radio);
        b.push(0);
        // the time of day in ms (the radio only echoes it)
        b.extend_from_slice(&((now_ms % 86_400_000) as u32).to_le_bytes());
        out.push((self.port, b));
    }

    /// The packets every stream answers: I am here, I am ready, pings. True if it was one.
    fn common(&mut self, d: &[u8], out: &mut Vec<(Port, Vec<u8>)>) -> bool {
        let (len, typ, seq) = (le32(d, 0) as usize, le16(d, 4), le16(d, 6));
        match (len, typ) {
            (0x10, T_I_AM_HERE) => {
                self.radio = le32(d, 8);
                self.here = true;
                self.control(T_READY, 1, out);
                true
            }
            (0x10, T_READY) => {
                self.radio = le32(d, 8);
                self.ready = true;
                true
            }
            (PING_LEN, T_PING) if d.len() >= PING_LEN => {
                if d[0x10] == 0 {
                    // the radio's ping: echoed back as a reply
                    let mut b = header(PING_LEN, T_PING, seq, self.me, self.radio);
                    b.push(1);
                    b.extend_from_slice(&d[0x11..0x15]);
                    out.push((self.port, b));
                } else if seq == self.ping_seq {
                    // the reply to ours
                    self.ping_seq = self.ping_seq.wrapping_add(1);
                }
                true
            }
            _ => false,
        }
    }

    /// Note a tracked packet from the radio; a gap is asked for again.
    fn track(&mut self, d: &[u8]) {
        let (len, typ, seq) = (le32(d, 0) as usize, le16(d, 4), le16(d, 6));
        if typ != T_DATA || len == PING_LEN || seq == 0 {
            return;
        }
        self.missing.retain(|m| m.0 != seq);
        let Some(hi) = self.rx_hi else {
            self.rx_hi = Some(seq);
            return;
        };
        let ahead = seq.wrapping_sub(hi);
        if ahead == 0 || ahead > 0x8000 {
            return; // old or repeated
        }
        if ahead > 50 {
            // too far: a new window
            self.rx_hi = Some(seq);
            return;
        }
        for k in 1..ahead {
            let m = hi.wrapping_add(k);
            if !self.missing.iter().any(|x| x.0 == m) {
                self.missing.push((m, 0));
            }
        }
        self.rx_hi = Some(seq);
    }

    /// Every 100 ms, ask for missing packets again, each at most 4 times.
    fn ask_again(&mut self, now: u64, out: &mut Vec<(Port, Vec<u8>)>) {
        if self.missing.is_empty() || now < self.t_retx + 100 {
            return;
        }
        self.t_retx = now;
        self.missing.iter_mut().for_each(|m| m.1 += 1);
        self.missing.retain(|m| m.1 <= 4);
        match self.missing.len() {
            0 => {}
            1 => self.control(T_RETRANSMIT, self.missing[0].0, out),
            n => {
                let mut b = header(0x10 + 4 * n, T_RETRANSMIT, 0, self.me, self.radio);
                for m in &self.missing {
                    b.extend_from_slice(&m.0.to_le_bytes());
                    b.extend_from_slice(&m.0.to_le_bytes());
                }
                out.push((self.port, b));
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, PartialOrd, Debug)]
enum Phase {
    /// waiting for the control stream to be ready
    Hello,
    /// login sent
    Login,
    /// logged in, the stream asked for
    Asked,
    /// the radio's ports known: the audio and CI-V streams starting or running
    Streams,
    Closed,
}

/// The session's timing, ms.
const HELLO_MS: u64 = 500;
const PING_MS: u64 = 500;
const IDLE_MS: u64 = 100;
const OPEN_MS: u64 = 100;
const TOKEN_RENEW_MS: u64 = 60_000;
const CIV_READ_MS: u64 = 1000;
/// The transmit/receive state (CI-V 1C 00): the decoder starts afresh when our own
/// transmission ends, so it is read more often than the rest.
const TX_READ_MS: u64 = 100;
/// the frequency is read more often than mode and pitch: the decoder follows the dial
const FREQ_READ_MS: u64 = 200;
/// No audio this long after the start: the radio is still holding an old session.
const FIRST_AUDIO_MS: u64 = 45_000;
/// No audio this long once it flowed: the session is lost.
const AUDIO_GAP_MS: u64 = 5_000;
/// Audio this long with no CI-V answer: the radio is holding CI-V for an earlier session
/// (seen on an IC-705 after a client went away without logging out); start again.
const CIV_MS: u64 = 15_000;
/// The login must have succeeded by then.
const LOGIN_MS: u64 = 15_000;

pub struct Client {
    cfg: Config,
    s: [Stream; 3],
    phase: Phase,
    t_start: u64,
    auth: u16,
    tokreq: u16,
    token: u32,
    t_token: u64,
    radio_civ: u8,
    civ_seq: u16,
    civ_open: bool,
    civ_answered: bool,
    t_open: u64,
    t_read: u64,
    t_freq_read: u64,
    t_tx_read: u64,
    t_audio: Option<u64>,
    sent_request: bool,
    left: bool,
    aseq: Option<u16>,
    audio_lost: usize,
    t_first_audio: Option<u64>,
    civ_queue: Vec<Vec<u8>>,
    events: Vec<Event>,
}

impl Client {
    /// A session from our IP and the local ports of our three sockets (control, CI-V,
    /// audio), starting at `now_ms`. `nonce` makes the token request unique (any number).
    pub fn new(cfg: Config, ip: [u8; 4], local: [u16; 3], now_ms: u64, nonce: u16) -> Self {
        let s = [
            Stream::new(Port::Control, stream_id(ip, local[0]), CONTROL_PORT),
            Stream::new(Port::Civ, stream_id(ip, local[1]), 0),
            Stream::new(Port::Audio, stream_id(ip, local[2]), 0),
        ];
        Self {
            cfg,
            s,
            phase: Phase::Hello,
            t_start: now_ms,
            auth: 0x30,
            tokreq: nonce.max(1),
            token: 0,
            t_token: 0,
            radio_civ: 0xA4,
            civ_seq: 0,
            civ_open: false,
            civ_answered: false,
            t_open: 0,
            t_read: 0,
            t_freq_read: 0,
            t_tx_read: 0,
            t_audio: None,
            sent_request: false,
            left: false,
            aseq: None,
            audio_lost: 0,
            t_first_audio: None,
            civ_queue: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Use another control port than 50001 (a radio set so, or a test).
    pub fn with_control_port(mut self, port: u16) -> Self {
        self.s[0].remote_port = port;
        self
    }

    /// The radio's port for a stream (0 while not known).
    pub fn remote_port(&self, p: Port) -> u16 {
        self.s[p as usize].remote_port
    }

    pub fn take_events(&mut self) -> Vec<Event> {
        core::mem::take(&mut self.events)
    }

    /// Send a CI-V command (the bytes after the addresses: command, sub-command, data) once
    /// CI-V answers. DistillCW's decoder never calls this (it only reads); it is for tools on
    /// the host, such as tuning the radio for a test.
    pub fn civ_command(&mut self, cmd: &[u8]) {
        self.civ_queue.push(cmd.to_vec());
    }

    /// Audio packets lost so far (filled with silence).
    pub fn audio_lost(&self) -> usize {
        self.audio_lost
    }

    pub fn streaming(&self) -> bool {
        self.t_audio.is_some()
    }

    fn fail(&mut self, why: &'static str) {
        if self.phase != Phase::Closed {
            self.phase = Phase::Closed;
            self.events.push(Event::Failed(why));
        }
    }

    /// The 16 bytes that open the login, token and stream request bodies.
    fn auth_head(&mut self, len: usize, kind: u8, token: u32) -> Vec<u8> {
        let mut b = Vec::with_capacity(len);
        b.extend_from_slice(&(len as u32).to_be_bytes());
        b.extend_from_slice(&[0x01, kind]);
        b.extend_from_slice(&self.auth.to_be_bytes());
        b.extend_from_slice(&[0, 0]);
        b.extend_from_slice(&self.tokreq.to_le_bytes());
        b.extend_from_slice(&token.to_le_bytes());
        self.auth = self.auth.wrapping_add(1);
        b
    }

    fn login(&mut self, out: &mut Vec<(Port, Vec<u8>)>) {
        let mut b = self.auth_head(0x70, 0x00, 0);
        b.extend_from_slice(&[0; 32]);
        b.extend_from_slice(&passcode(&self.cfg.user));
        b.extend_from_slice(&passcode(&self.cfg.pass));
        let mut name = [0u8; 16];
        let n = self.cfg.name.len().min(16);
        name[..n].copy_from_slice(&self.cfg.name.as_bytes()[..n]);
        b.extend_from_slice(&name);
        b.extend_from_slice(&[0; 16]);
        debug_assert_eq!(b.len(), 0x70);
        self.s[0].tracked(&b, out);
    }

    /// kind: 0x02 confirm, 0x05 renew, 0x01 remove
    fn token(&mut self, kind: u8, out: &mut Vec<(Port, Vec<u8>)>) {
        let mut b = self.auth_head(0x30, kind, self.token);
        b.extend_from_slice(&[0; 4]);
        b.extend_from_slice(&0x0798u16.to_be_bytes());
        b.extend_from_slice(&[0; 26]);
        debug_assert_eq!(b.len(), 0x30);
        self.s[0].tracked(&b, out);
    }

    /// Ask for the streams: receive audio, PCM 16-bit mono at 8 kHz, no transmit.
    fn request_stream(&mut self, rec: &[u8], out: &mut Vec<(Port, Vec<u8>)>, local: [u16; 2]) {
        let mut b = self.auth_head(0x80, 0x03, self.token);
        let commoncap = le16(rec, 0x07);
        if commoncap == 0x8010 {
            // radios that identify by MAC address
            b.extend_from_slice(&[0; 7]);
            b.extend_from_slice(&0x8010u16.to_le_bytes());
            b.push(0);
            b.extend_from_slice(&rec[0x0A..0x10]);
        } else {
            b.extend_from_slice(&rec[0x00..0x10]);
        }
        b.extend_from_slice(&[0; 16]);
        b.extend_from_slice(&rec[0x10..0x30]);
        b.extend_from_slice(&passcode(&self.cfg.user));
        // rx on, tx off, rx codec 0x04 (PCM, 1 channel, 16 bit), tx codec none
        b.extend_from_slice(&[1, 0, 0x04, 0x00]);
        for v in [AUDIO_RATE, AUDIO_RATE, local[0] as u32, local[1] as u32, 150] {
            b.extend_from_slice(&v.to_be_bytes());
        }
        b.push(1);
        b.extend_from_slice(&[0; 7]);
        debug_assert_eq!(b.len(), 0x80);
        self.s[0].tracked(&b, out);
    }

    fn civ_send(&mut self, cmd: &[u8], out: &mut Vec<(Port, Vec<u8>)>) {
        let mut frame = vec![0xFE, 0xFE, self.radio_civ, 0xE0];
        frame.extend_from_slice(cmd);
        frame.push(0xFD);
        let mut b = vec![0xC1];
        b.extend_from_slice(&(frame.len() as u16).to_le_bytes());
        b.extend_from_slice(&self.civ_seq.to_be_bytes());
        b.extend_from_slice(&frame);
        self.civ_seq = self.civ_seq.wrapping_add(1);
        self.s[1].tracked(&b, out);
    }

    /// CI-V open (magic 0x04) or close (0x00).
    fn civ_magic(&mut self, magic: u8, out: &mut Vec<(Port, Vec<u8>)>) {
        let mut b = vec![0xC0, 0x01, 0x00];
        b.extend_from_slice(&self.civ_seq.to_be_bytes());
        b.push(magic);
        self.civ_seq = self.civ_seq.wrapping_add(1);
        self.s[1].tracked(&b, out);
    }

    /// A packet from the radio on stream `p`. `local` are our CI-V and audio ports (needed
    /// for the stream request).
    pub fn handle(&mut self, p: Port, d: &[u8], now: u64, local: [u16; 2], out: &mut Vec<(Port, Vec<u8>)>) {
        if d.len() < 0x10 || self.phase == Phase::Closed {
            return;
        }
        let i = p as usize;
        if p == Port::Control {
            self.s[0].track(d);
        }
        if self.s[i].common(d, out) {
            if p == Port::Control && self.s[0].ready && self.phase == Phase::Hello {
                self.login(out);
                self.phase = Phase::Login;
            }
            return;
        }
        let (len, typ) = (le32(d, 0) as usize, le16(d, 4));
        if len != d.len() || typ == T_RETRANSMIT {
            return;
        }
        match p {
            Port::Control => self.control_packet(d, now, local, out),
            Port::Audio => {
                if len > 0x18 {
                    let mut pcm: Vec<i16> = Vec::new();
                    let n = (len - 0x18) / 2;
                    // the audio's own sequence: packets lost on the way are filled with
                    // silence (up to half a second), so the time base holds
                    let aseq = be16(d, 0x12);
                    if let Some(prev) = self.aseq {
                        let gap = aseq.wrapping_sub(prev).wrapping_sub(1) as usize;
                        if (1..=25).contains(&gap) {
                            pcm.resize(gap * n, 0);
                            self.audio_lost += gap;
                        } else if gap > 0x8000 {
                            return; // late or repeated
                        }
                    }
                    self.aseq = Some(aseq);
                    pcm.extend(d[0x18..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])));
                    self.t_audio = Some(now);
                    self.t_first_audio.get_or_insert(now);
                    self.events.push(Event::Audio(pcm));
                }
            }
            Port::Civ => {
                if len > 0x15 && le16(d, 0x11) as usize + 0x15 == len {
                    self.civ_answered = true;
                    for f in civ_frames(&d[0x15..]) {
                        // to us (0xE0), from the radio
                        if f.len() < 3 || f[0] != 0xE0 {
                            continue;
                        }
                        match f[2] {
                            0x00 | 0x03 if f.len() >= 8 => self.events.push(Event::Freq(bcd_freq(&f[3..8]))),
                            0x01 | 0x04 if f.len() >= 4 => self.events.push(Event::Mode { mode: f[3], filter: f.get(4).copied().unwrap_or(0) }),
                            // CW pitch: a level 0-255 (4 BCD digits) for 300-900 Hz
                            0x14 if f.len() >= 6 && f[3] == 0x09 => {
                                let v = bcd(f[4]) as f64 * 100.0 + bcd(f[5]) as f64;
                                self.events.push(Event::Pitch(300.0 + (v * 600.0 / 255.0 / 5.0).round() * 5.0));
                            }
                            // transmit/receive: 00 receive, 01 transmit
                            0x1C if f.len() >= 5 && f[3] == 0x00 => self.events.push(Event::Tx(f[4] == 0x01)),
                            0xFB => self.events.push(Event::CivAck(true)),
                            0xFA => self.events.push(Event::CivAck(false)),
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    fn control_packet(&mut self, d: &[u8], now: u64, local: [u16; 2], out: &mut Vec<(Port, Vec<u8>)>) {
        let len = d.len();
        if len == LOGIN_RESPONSE_LEN && self.phase == Phase::Login {
            if le32(d, 0x30) == LOGIN_REFUSED {
                self.fail("login refused: the user name or password");
                return;
            }
            if le16(d, 0x1A) == self.tokreq {
                self.token = le32(d, 0x1C);
                self.token(0x02, out);
                self.t_token = now;
                self.phase = Phase::Asked;
                self.events.push(Event::LoggedIn);
            }
        } else if len >= CAPS_HEAD + CAPS_REC && (len - CAPS_HEAD) % CAPS_REC == 0 && self.phase == Phase::Asked && self.s[1].remote_port == 0 {
            let rec = d[CAPS_HEAD..CAPS_HEAD + CAPS_REC].to_vec();
            let name = String::from_utf8_lossy(&rec[0x10..0x30]).trim_end_matches('\0').to_string();
            self.radio_civ = rec[0x52];
            self.events.push(Event::Radio { name, civ: self.radio_civ });
            if !self.sent_request {
                self.request_stream(&rec, out, local);
                self.sent_request = true;
            }
        } else if len == STATUS_LEN {
            if le32(d, 0x30) == 0xFFFF_FFFF {
                self.fail("the radio refused the stream (another client connected?)");
                return;
            }
            let (civ, audio) = (be16(d, 0x42), be16(d, 0x46));
            if civ != 0 && audio != 0 && self.s[1].remote_port == 0 {
                self.s[1].remote_port = civ;
                self.s[2].remote_port = audio;
                self.phase = Phase::Streams;
            }
        } else if len == CONNINFO_LEN {
            // the radio's own stream information (busy flag at 0x60): nothing to do
        } else if len == TOKEN_LEN && d[0x15] == 0x05 && d[0x14] == 0x02 && le32(d, 0x30) == 0xFFFF_FFFF {
            self.fail("the radio refused to renew the login");
        }
    }

    /// Timers: hellos, pings, idles, the CI-V open and reads, token renewal, time-outs.
    pub fn poll(&mut self, now: u64, out: &mut Vec<(Port, Vec<u8>)>) {
        if self.phase == Phase::Closed {
            return;
        }
        if self.phase < Phase::Asked && now > self.t_start + LOGIN_MS {
            self.fail("no answer to the login (is the radio's network remote on, the address right?)");
            return;
        }
        match self.t_audio {
            None if now > self.t_start + FIRST_AUDIO_MS => {
                self.fail("no audio (the radio may still hold an earlier session)");
                return;
            }
            Some(t) if now > t + AUDIO_GAP_MS => {
                self.fail("the audio stopped");
                return;
            }
            Some(_) if !self.civ_answered && now > self.t_first_audio.unwrap_or(now) + CIV_MS => {
                self.fail("no CI-V answer (the radio may hold it for an earlier session)");
                return;
            }
            _ => {}
        }
        for i in 0..3 {
            let st = &mut self.s[i];
            if st.remote_port == 0 {
                continue;
            }
            if !st.here && now >= st.t_hello + HELLO_MS {
                st.t_hello = now;
                st.control(T_ARE_YOU_THERE, 0, out);
            }
            // pings of our own on every stream; idles on control and CI-V
            if st.here && now >= st.t_ping + PING_MS {
                st.t_ping = now;
                st.ping(now, out);
            }
            if st.here && st.port != Port::Audio && (st.port == Port::Control || st.ready) && now >= st.t_idle + IDLE_MS {
                st.t_idle = now;
                st.tracked(&[], out);
            }
        }
        self.s[0].ask_again(now, out);
        if self.token != 0 && now >= self.t_token + TOKEN_RENEW_MS {
            self.t_token = now;
            self.token(0x05, out);
        }
        // CI-V: open, again every 100 ms until the radio answers; the first read right after
        // each open (the radio says nothing of its own); then the reads every second
        if self.s[1].ready {
            if !self.civ_answered && now >= self.t_open + OPEN_MS {
                self.t_open = now;
                self.civ_magic(0x04, out);
                self.civ_open = true;
                self.civ_send(&[0x03], out);
            } else if self.civ_answered && !self.civ_queue.is_empty() {
                let cmd = self.civ_queue.remove(0);
                self.civ_send(&cmd, out);
            } else if self.civ_answered {
                if now >= self.t_read + CIV_READ_MS {
                    self.t_read = now;
                    self.t_freq_read = now;
                    self.civ_send(&[0x03], out);
                    self.civ_send(&[0x04], out);
                    self.civ_send(&[0x14, 0x09], out);
                } else if now >= self.t_freq_read + FREQ_READ_MS {
                    self.t_freq_read = now;
                    self.civ_send(&[0x03], out);
                }
                if now >= self.t_tx_read + TX_READ_MS {
                    self.t_tx_read = now;
                    self.civ_send(&[0x1C, 0x00], out);
                }
            }
        }
    }

    /// Leave: close CI-V, the audio stream, the login and the control stream.
    pub fn close(&mut self, out: &mut Vec<(Port, Vec<u8>)>) {
        if self.left {
            return;
        }
        self.left = true;
        if self.civ_open && self.s[1].here {
            self.civ_magic(0x00, out);
        }
        for i in [1, 2] {
            if self.s[i].here {
                self.s[i].control(T_DISCONNECT, 0, out);
            }
        }
        if self.token != 0 {
            self.token(0x01, out);
        }
        if self.s[0].here {
            self.s[0].control(T_DISCONNECT, 0, out);
        }
        self.phase = Phase::Closed;
    }
}
