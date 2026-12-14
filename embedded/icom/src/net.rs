//! [`Client`] over UDP: three sockets, non-blocking, polled.

use std::io;
use std::net::{Ipv4Addr, SocketAddrV4, UdpSocket};
use std::time::Instant;

use crate::{Client, Config, Event, Port, PORTS};

pub struct Radio {
    pub client: Client,
    socks: [UdpSocket; 3],
    local: [u16; 3],
    addr: Ipv4Addr,
    t0: Instant,
    out: Vec<(Port, Vec<u8>)>,
    buf: Vec<u8>,
}

impl Radio {
    /// Start a session with the radio at `addr` (control port `control_port`, 50001 normally).
    pub fn connect(addr: Ipv4Addr, control_port: u16, cfg: Config) -> io::Result<Self> {
        // our own address on the way to the radio
        let probe = UdpSocket::bind("0.0.0.0:0")?;
        probe.connect(SocketAddrV4::new(addr, control_port))?;
        let ip = match probe.local_addr()?.ip() {
            std::net::IpAddr::V4(v) => v.octets(),
            _ => return Err(io::Error::other("not IPv4")),
        };
        drop(probe);
        let mk = || -> io::Result<UdpSocket> {
            let s = UdpSocket::bind("0.0.0.0:0")?;
            s.set_nonblocking(true)?;
            Ok(s)
        };
        let socks = [mk()?, mk()?, mk()?];
        let local = [socks[0].local_addr()?.port(), socks[1].local_addr()?.port(), socks[2].local_addr()?.port()];
        let t0 = Instant::now();
        let nonce = (t0.elapsed().as_nanos() as u16) ^ local[0].rotate_left(7) ^ 0x5a5a;
        let client = Client::new(cfg, ip, local, 0, nonce).with_control_port(control_port);
        Ok(Self { client, socks, local, addr, t0, out: Vec::new(), buf: vec![0u8; 2048] })
    }

    pub fn now_ms(&self) -> u64 {
        self.t0.elapsed().as_millis() as u64
    }

    /// Read whatever has come, run the timers, send; returns the events.
    pub fn poll(&mut self) -> io::Result<Vec<Event>> {
        for p in PORTS {
            loop {
                match self.socks[p as usize].recv_from(&mut self.buf) {
                    Ok((n, from)) => {
                        // only the radio's packets
                        if from.ip() == std::net::IpAddr::V4(self.addr) {
                            let now = self.now_ms();
                            let d = self.buf[..n].to_vec();
                            self.client.handle(p, &d, now, [self.local[1], self.local[2]], &mut self.out);
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    Err(e) => return Err(e),
                }
            }
        }
        let now = self.now_ms();
        self.client.poll(now, &mut self.out);
        self.flush()?;
        Ok(self.client.take_events())
    }

    fn flush(&mut self) -> io::Result<()> {
        for (p, b) in self.out.drain(..) {
            let port = self.client.remote_port(p);
            if port != 0 {
                match self.socks[p as usize].send_to(&b, SocketAddrV4::new(self.addr, port)) {
                    Ok(_) => {}
                    // a full send buffer: the packet is lost, as on the air
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(())
    }

    /// Log out (best effort).
    pub fn close(&mut self) {
        self.client.close(&mut self.out);
        self.flush().ok();
    }
}

impl Drop for Radio {
    fn drop(&mut self) {
        self.close();
    }
}
