//! A telnet server in the DX cluster's format, as CW Skimmer Server and RBN serve: a logger
//! (N1MM+, zLog, CTESTWIN, ...) connects, gives a callsign at `Please enter your call:`, and then
//! reads one `DX de ...` line per spot. What it sends afterwards (`set/...` commands) is ignored.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::spot::{Kind, Spot};

/// One spot line: `DX de JL1NIE-#:   7012.3  JA1ABC       CW 25 dB  CQ        1234Z`
/// (frequency in kHz, the classic cluster columns: call from column 27, time at the end).
pub fn dx_line(spotter: &str, s: &Spot, hhmm: u32) -> String {
    let snr = s.snr_db.map(|v| format!("{v:>3.0} dB")).unwrap_or_else(|| "      ".into());
    let kind = match s.kind {
        Kind::Cq => "CQ",
        Kind::Heard => "",
    };
    let comment = format!("CW {snr}  {kind}");
    format!("DX de {:<10}{:>8.1}  {:<13}{:<30}{:04}Z", format!("{spotter}:"), s.hz / 1000.0, s.call, comment, hhmm)
}

/// UTC hours and minutes, `HHMM`, of the system clock.
pub fn utc_hhmm() -> u32 {
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let m = (s / 60) % (24 * 60);
    (m / 60 * 100 + m % 60) as u32
}

#[derive(Clone)]
pub struct Cluster {
    clients: Arc<Mutex<Vec<(String, TcpStream)>>>,
    pub port: u16,
}

impl Cluster {
    /// Listen on `addr` (`0.0.0.0:7300`, CW Skimmer's port); `me` is the server's callsign in
    /// the greeting.
    pub fn start(addr: &str, me: &str) -> std::io::Result<Self> {
        let l = TcpListener::bind(addr)?;
        let port = l.local_addr()?.port();
        let clients: Arc<Mutex<Vec<(String, TcpStream)>>> = Arc::default();
        let (cl, me) = (clients.clone(), me.to_string());
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let (cl, me) = (cl.clone(), me.clone());
                std::thread::spawn(move || {
                    let _ = serve(s, &me, &cl);
                });
            }
        });
        Ok(Self { clients, port })
    }

    /// Send a line to every logged-in client; a client that cannot take it is dropped.
    pub fn send(&self, line: &str) {
        let mut cl = self.clients.lock().unwrap();
        cl.retain_mut(|(_, s)| s.write_all(format!("{line}\r\n").as_bytes()).is_ok());
    }

    /// The callsigns of the clients logged in.
    pub fn clients(&self) -> Vec<String> {
        self.clients.lock().unwrap().iter().map(|c| c.0.clone()).collect()
    }
}

fn serve(s: TcpStream, me: &str, clients: &Mutex<Vec<(String, TcpStream)>>) -> std::io::Result<()> {
    s.set_nodelay(true)?;
    // a logger that stops reading must not stall the spots to everyone else
    s.set_write_timeout(Some(Duration::from_secs(2)))?;
    let mut w = s.try_clone()?;
    let mut r = BufReader::new(s.try_clone()?);
    w.write_all(b"Please enter your call: ")?;
    let mut call = String::new();
    s.set_read_timeout(Some(Duration::from_secs(60)))?;
    r.read_line(&mut call)?;
    // telnet option bytes (IAC ...) a client may send first
    let call: String = call.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '/' || *c == '-').collect::<String>().to_uppercase();
    if call.is_empty() {
        return Ok(());
    }
    w.write_all(format!("\r\nHello {call}, this is {me} (DistillCW CW skimmer)\r\n\r\n{me} de DistillCW >\r\n").as_bytes())?;
    clients.lock().unwrap().push((call.clone(), w));
    // read and ignore the client's commands until it goes; then drop it
    s.set_read_timeout(None)?;
    let mut line = String::new();
    while r.read_line(&mut line).is_ok_and(|n| n > 0) {
        line.clear();
    }
    clients.lock().unwrap().retain(|(c, w)| !(c == &call && w.peer_addr().ok() == s.peer_addr().ok()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spot_line_columns() {
        let s = Spot { t: 0.0, hz: 7_012_345.0, call: "JA1ABC".into(), snr_db: Some(24.6), kind: Kind::Cq };
        let l = dx_line("JL1NIE-#", &s, 1234);
        assert!(l.starts_with("DX de JL1NIE-#:   7012.3  JA1ABC "), "{l}");
        assert_eq!(&l[26..32], "JA1ABC");
        assert!(l.ends_with("1234Z"));
        assert!(l.contains("CW  25 dB  CQ"), "{l}");
    }

    #[test]
    fn a_client_logs_in_and_gets_spots() {
        let c = Cluster::start("127.0.0.1:0", "JL1NIE-#").unwrap();
        let s = TcpStream::connect(("127.0.0.1", c.port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut r = BufReader::new(s.try_clone().unwrap());
        let mut buf = [0u8; 24];
        std::io::Read::read_exact(&mut r, &mut buf).unwrap();
        assert_eq!(&buf, b"Please enter your call: ");
        (&s).write_all(b"jh1xyz\r\n").unwrap();
        let mut l = String::new();
        while !l.contains('>') {
            l.clear();
            r.read_line(&mut l).unwrap();
        }
        // the server has the client once the prompt is out
        for _ in 0..100 {
            if c.clients() == ["JH1XYZ"] {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        c.send("DX de X: 7000.0 TEST");
        l.clear();
        r.read_line(&mut l).unwrap();
        assert_eq!(l, "DX de X: 7000.0 TEST\r\n");
        drop((r, s));
        for _ in 0..100 {
            c.send("x");
            if c.clients().is_empty() {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("a client that went is still there");
    }
}
