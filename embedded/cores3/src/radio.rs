//! The IC-705 over Wi-Fi: join the network, keep a network-remote session going, resample the
//! receive audio to 3200 Hz and hand it on in 0.1 s blocks; the frequency, mode and CW pitch
//! read over CI-V go to [`Status`], and so does whether we are transmitting.

use std::net::Ipv4Addr;
use std::sync::mpsc::SyncSender;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use distillcw_icom::net::Radio;
use distillcw_icom::{Config, Event, AUDIO_RATE, CONTROL_PORT};
use distillcw_tiny::resample::Resampler;

use crate::settings::Settings;
use crate::wifi::{self, Wifi};

#[derive(Clone, Default)]
pub struct Status {
    /// what is happening, for the status line
    pub state: String,
    pub freq: Option<u64>,
    pub mode: Option<u8>,
    pub pitch: Option<f64>,
    /// audio packets lost (filled with silence), blocks dropped for want of room
    pub lost: usize,
    pub dropped: usize,
    /// the audio is flowing
    pub live: bool,
    /// our transmitter is on (CI-V 1C 00, read every 0.1 s)
    pub tx: bool,
}

fn set(st: &Mutex<Status>, f: impl FnOnce(&mut Status)) {
    f(&mut st.lock().unwrap());
}

/// Runs for good: (re)join the network, (re)start sessions.
pub fn run(mut wifi: Wifi, s: Settings, out: SyncSender<Vec<f32>>, st: &Mutex<Status>) -> ! {
    let Ok(addr) = s.radio.parse::<Ipv4Addr>() else {
        set(st, |x| x.state = format!("bad radio address {:?}", s.radio));
        loop {
            std::thread::sleep(Duration::from_secs(60));
        }
    };
    loop {
        if !wifi.is_connected().unwrap_or(false) {
            set(st, |x| {
                x.state = format!("joining {}", s.ssid);
                x.live = false;
            });
            match wifi::join(&mut wifi, &s) {
                Ok(ip) => log::info!("[wifi] joined {} as {ip}", s.ssid),
                Err(e) => {
                    log::warn!("[wifi] {e:?}");
                    set(st, |x| x.state = format!("no Wi-Fi ({})", s.ssid));
                    wifi.disconnect().ok();
                    std::thread::sleep(Duration::from_secs(3));
                    continue;
                }
            }
        }
        set(st, |x| x.state = format!("connecting to {addr}"));
        session(addr, &s, &out, st);
        set(st, |x| x.live = false);
        std::thread::sleep(Duration::from_secs(2));
    }
}

/// One session, until it fails.
fn session(addr: Ipv4Addr, s: &Settings, out: &SyncSender<Vec<f32>>, st: &Mutex<Status>) {
    let cfg = Config { user: s.user.clone(), pass: s.pass.clone(), name: "DistillCW".into() };
    let mut r = match Radio::connect(addr, CONTROL_PORT, cfg) {
        Ok(r) => r,
        Err(e) => {
            set(st, |x| x.state = format!("network: {e}"));
            return;
        }
    };
    let mut rs = Resampler::new(AUDIO_RATE as f64);
    let mut x = Vec::new();
    let mut y: Vec<f32> = Vec::new();
    let mut t_log = Instant::now();
    loop {
        let events = match r.poll() {
            Ok(e) => e,
            Err(e) => {
                set(st, |x| x.state = format!("network: {e}"));
                return;
            }
        };
        for e in events {
            match e {
                Event::Audio(pcm) => {
                    x.clear();
                    x.extend(pcm.iter().map(|&v| v as f32 / 32768.0));
                    rs.process(&x, &mut y);
                    while y.len() >= 320 {
                        let blk: Vec<f32> = y.drain(..320).collect();
                        if out.try_send(blk).is_err() {
                            set(st, |s| s.dropped += 1);
                        }
                    }
                    let lost = r.client.audio_lost();
                    set(st, |s| {
                        if !s.live {
                            s.state = "receiving".into();
                            log::info!("[radio] audio arriving");
                        }
                        s.live = true;
                        s.lost = lost;
                    });
                }
                Event::LoggedIn => {
                    log::info!("[radio] logged in");
                    set(st, |x| x.state = "logged in".into())
                }
                Event::Radio { name, .. } => log::info!("[radio] {name}"),
                Event::Freq(f) => set(st, |x| {
                    if x.freq != Some(f) {
                        log::info!("[radio] {:.3} kHz", f as f64 / 1000.0);
                    }
                    x.freq = Some(f)
                }),
                Event::Mode { mode, .. } => set(st, |x| {
                    if x.mode != Some(mode) {
                        log::info!("[radio] mode {}", distillcw_icom::mode_name(mode));
                    }
                    x.mode = Some(mode)
                }),
                Event::Pitch(p) => set(st, |x| {
                    if x.pitch != Some(p) {
                        log::info!("[radio] CW pitch {p} Hz");
                    }
                    x.pitch = Some(p)
                }),
                Event::Tx(on) => set(st, |x| {
                    if x.tx != on {
                        log::info!("[radio] {}", if on { "transmitting" } else { "receiving" });
                    }
                    x.tx = on
                }),
                Event::CivAck(_) => {}
                Event::Failed(w) => {
                    log::warn!("[radio] {w}");
                    set(st, |x| x.state = w.into());
                    return;
                }
            }
        }
        if t_log.elapsed() > Duration::from_secs(60) {
            t_log = Instant::now();
            let s = st.lock().unwrap().clone();
            log::info!("[radio] {:?} Hz, lost {} packets, dropped {} blocks", s.freq, s.lost, s.dropped);
        }
        // one FreeRTOS tick: a shorter sleep is a busy wait on esp-idf, which kept the screen
        // and the decoder (below this task) from running at all
        std::thread::sleep(Duration::from_millis(10));
    }
}
