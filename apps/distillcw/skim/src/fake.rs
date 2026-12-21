// SPDX-License-Identifier: MIT
//! A stand-in SpyServer serving the synthetic ALL JA band ([`crate::scene`]), to try the skimmer
//! end to end over a real socket without a radio (`examples/fake_spyserver.rs`).
//!
//! From mfsk-core's `apps/skimmer/core/src/fake.rs` (GPL-3.0 there), by the same author, who
//! relicensed it MIT for DistillCW. Kept: the server side of the protocol, as small as a client
//! needs (HELLO answered by DEVICE_INFO and CLIENT_SYNC; the IQ format, centre, decimation and
//! streaming settings kept; CLIENT_SYNC when the decimation changes, as a real server's does; PING
//! answered by PONG; while streaming, IQ at the rate the decimation says, paced by the wall
//! clock). Changed: the device is an Airspy HF+ (912 kS/s, decimation 0-8), and the band is the
//! CW scene instead of a JTTY script.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use distillcw_core::demo::Rng;
use num_complex::Complex32;

use crate::scene::{Scene, SceneConfig, Station};
use crate::spyserver::*;

/// The rates offered: 912 kS/s down to 3.6 kS/s, as an Airspy HF+.
const MAX_RATE: u32 = 912_000;
const MIN_DECIMATION: u32 = 0;
const MAX_DECIMATION: u32 = 8;
const DEVICE_HF_PLUS: u32 = 2;

/// A running stand-in; dropping it stops it.
pub struct FakeServer {
    pub addr: SocketAddr,
    /// the band of the client served last (its stations so far)
    pub truth: Arc<Mutex<Vec<Station>>>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl FakeServer {
    /// Listen on `addr` (port 0: any) and serve clients one at a time, each a band of its own
    /// from `scene` (the same seed: the same band). `noise` is the noise's RMS, of full scale.
    pub fn start(addr: &str, scene: SceneConfig, noise: f32) -> std::io::Result<FakeServer> {
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let truth: Arc<Mutex<Vec<Station>>> = Arc::default();
        let (flag, tr) = (stop.clone(), truth.clone());
        let handle = std::thread::spawn(move || {
            while !flag.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((s, peer)) => {
                        eprintln!("fake spyserver: {peer} connected");
                        let _ = s.set_nonblocking(false);
                        let _ = serve(s, &scene, noise, &flag, &tr);
                        eprintln!("fake spyserver: {peer} left");
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    Err(_) => break,
                }
            }
        });
        Ok(FakeServer { addr, truth, stop, handle: Some(handle) })
    }
}

impl Drop for FakeServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn send(w: &mut impl Write, kind: u32, seq: &mut u32, body: &[u8]) -> std::io::Result<()> {
    let mut m = Vec::with_capacity(20 + body.len());
    for v in [PROTOCOL_VERSION, kind, 0, *seq, body.len() as u32] {
        m.extend_from_slice(&v.to_le_bytes());
    }
    m.extend_from_slice(body);
    *seq = seq.wrapping_add(1);
    w.write_all(&m)
}

fn words_to_bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// What the client has set.
struct State {
    format: u32,
    center_hz: u32,
    decimation: u32,
    streaming: bool,
}

impl State {
    fn rate(&self) -> u32 {
        MAX_RATE >> self.decimation
    }
}

fn client_sync(s: &State) -> Vec<u8> {
    // can_control, gain, device centre, IQ centre, then the ranges; the device follows the IQ
    words_to_bytes(&[1, 4, s.center_hz, s.center_hz, 0, 0, 0, 0, 0, 0, 0, 0, 0])
}

fn device_info() -> Vec<u8> {
    let mut w = [0u32; 14];
    w[0] = DEVICE_HF_PLUS;
    w[2] = MAX_RATE;
    w[3] = 780_000; // usable band
    w[4] = MAX_DECIMATION;
    w[6] = 8; // max gain index
    w[10] = MIN_DECIMATION;
    words_to_bytes(&w)
}

/// A client: read its commands without blocking the IQ, answer them, and stream.
fn serve(mut sock: TcpStream, cfg: &SceneConfig, noise: f32, stop: &AtomicBool, truth: &Mutex<Vec<Station>>) -> std::io::Result<()> {
    sock.set_nodelay(true)?;
    sock.set_read_timeout(Some(Duration::from_millis(5)))?;
    let mut seq = 0u32;
    let mut st = State { format: FORMAT_FLOAT, center_hz: 7_030_000, decimation: 3, streaming: false };
    let mut inbox: Vec<u8> = Vec::new();
    let mut scene: Option<Scene> = None;
    let mut nr = Rng::new(cfg.seed ^ 0x5eed);
    let mut next_block = Instant::now();
    while !stop.load(Ordering::Relaxed) {
        // Commands: [u32 command][u32 length][body].
        let mut buf = [0u8; 4096];
        match sock.read(&mut buf) {
            Ok(0) => return Ok(()),
            Ok(k) => inbox.extend_from_slice(&buf[..k]),
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {}
            Err(e) => return Err(e),
        }
        while inbox.len() >= 8 {
            let cmd = u32::from_le_bytes(inbox[0..4].try_into().unwrap());
            let len = u32::from_le_bytes(inbox[4..8].try_into().unwrap()) as usize;
            if inbox.len() < 8 + len {
                break;
            }
            let body: Vec<u8> = inbox[8..8 + len].to_vec();
            inbox.drain(..8 + len);
            match cmd {
                CMD_HELLO => {
                    send(&mut sock, MSG_DEVICE_INFO, &mut seq, &device_info())?;
                    send(&mut sock, MSG_CLIENT_SYNC, &mut seq, &client_sync(&st))?;
                }
                CMD_PING => send(&mut sock, MSG_PONG, &mut seq, &[])?,
                CMD_SET_SETTING if body.len() >= 8 => {
                    let w = words(&body);
                    let (setting, value) = (w[0], w[1]);
                    match setting {
                        SET_IQ_FORMAT => st.format = value,
                        SET_IQ_FREQUENCY => st.center_hz = value,
                        SET_IQ_DECIMATION => {
                            st.decimation = value.clamp(MIN_DECIMATION, MAX_DECIMATION);
                            send(&mut sock, MSG_CLIENT_SYNC, &mut seq, &client_sync(&st))?;
                        }
                        SET_STREAMING_ENABLED => {
                            if value != 0 && !st.streaming {
                                // the band starts when the stream does
                                scene = Some(Scene::new(cfg.clone()));
                                next_block = Instant::now();
                            }
                            st.streaming = value != 0;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        let Some(sc) = scene.as_mut().filter(|_| st.streaming) else { continue };
        // One block of IQ (50 ms), when it is due.
        let rate = st.rate();
        let block = (rate / 20) as usize;
        if Instant::now() < next_block {
            std::thread::sleep(Duration::from_millis(2));
            continue;
        }
        next_block += Duration::from_secs_f64(block as f64 / rate as f64);
        let mut iq = vec![Complex32::new(0.0, 0.0); block];
        sc.fill(rate as f64, st.center_hz as f64, &mut nr, &mut iq);
        *truth.lock().unwrap() = sc.truth().to_vec();
        let (kind, body) = match st.format {
            FORMAT_INT16 => (
                MSG_INT16_IQ,
                iq.iter()
                    .flat_map(|v| [v.re, v.im])
                    .flat_map(|v| ((v * noise * 32_767.0).clamp(-32_768.0, 32_767.0) as i16).to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
            _ => (MSG_FLOAT_IQ, iq.iter().flat_map(|v| [v.re * noise, v.im * noise]).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()),
        };
        send(&mut sock, kind, &mut seq, &body)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The client's handshake against the stand-in: device, the rate it picks for 40 m, and IQ
    /// at that rate in int16.
    #[test]
    fn handshake_and_iq() {
        let srv = FakeServer::start("127.0.0.1:0", SceneConfig { runners: 5, ..Default::default() }, 0.002).unwrap();
        let mut c = Conn::connect(&srv.addr.to_string()).unwrap();
        let stop = AtomicBool::new(false);
        let mut hello = PROTOCOL_VERSION.to_le_bytes().to_vec();
        hello.extend_from_slice(b"test");
        c.command(CMD_HELLO, &hello).unwrap();
        let dev = Device::parse(&c.read(&stop).unwrap().body);
        assert_eq!(dev.max_rate, 912_000);
        assert_eq!(dev.rates.iter().find(|r| r.1 as f64 * 0.45 >= 30_600.0), Some(&(3, 114_000)));
        let _ = c.read(&stop).unwrap();
        c.set(SET_IQ_FORMAT, FORMAT_INT16).unwrap();
        c.set(SET_IQ_FREQUENCY, 7_030_000).unwrap();
        c.set(SET_IQ_DECIMATION, 3).unwrap();
        let s = Sync::parse(&c.read(&stop).unwrap().body);
        assert_eq!(s.iq_hz, 7_030_000.0);
        c.set(SET_STREAMING_ENABLED, 1).unwrap();
        let t = Instant::now();
        let mut n = 0;
        while n < 114_000 / 2 {
            let m = c.read(&stop).unwrap();
            n += to_complex(m.kind, &m.body).unwrap().len();
        }
        // paced by the wall clock
        assert!(t.elapsed() >= Duration::from_millis(400), "{:?}", t.elapsed());
        assert!(srv.truth.lock().unwrap().iter().filter(|s| s.runner).count() >= 5);
    }
}
