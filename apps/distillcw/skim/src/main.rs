//! distillcw-skim: a contest skimmer for a whole CW band.
//!
//!     distillcw-skim --spyserver HOST:PORT [--span 7000 7060] [--centre KHZ] [--gain N]
//!     distillcw-skim --iq FILE.cf32 [--iq-fs 114000] [--iq-centre 7030] [--realtime]
//!       [--call JL1NIE] [--port 7300] [--threads N (default: half the CPUs; at most all but one)] [--model PATH.dcwt (default: the one built in)]
//!       [--float (the model in float32; int8 by default, twice as fast)]
//!
//! Spots go to stdout and, in the DX cluster's format, to every logger connected over telnet
//! (`--port`, 0 for none). Frequencies are in kHz on the command line.

use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use distillcw_core::decoder::{Error, Model};
use distillcw_core::engine::Config;
use distillcw_skim::cluster::{dx_line, utc_hhmm, Cluster};
use distillcw_skim::spyserver::*;
use distillcw_skim::{Skimmer, Spot};

struct Args {
    spyserver: Option<String>,
    iq: Option<String>,
    iq_fs: u32,
    iq_centre: f64,
    span: (f64, f64),
    centre: Option<f64>,
    gain: Option<u32>,
    realtime: bool,
    call: String,
    port: u16,
    /// a model file; none: the one built in
    model: Option<String>,
    /// a .dcwt model in float32 rather than int8
    float: bool,
    threads: Option<usize>,
}

fn usage() -> ! {
    eprintln!("{}", include_str!("main.rs").lines().take_while(|l| l.starts_with("//!")).map(|l| l.trim_start_matches("//!")).collect::<Vec<_>>().join("\n"));
    std::process::exit(2)
}

fn args() -> Args {
    let mut a = Args {
        spyserver: None,
        iq: None,
        iq_fs: 114_000,
        iq_centre: 7_030_000.0,
        span: (7_000_000.0, 7_060_000.0),
        centre: None,
        gain: None,
        realtime: false,
        call: "JL1NIE".into(),
        port: 7300,
        model: None,
        float: false,
        threads: None,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let next = |i: &mut usize| -> String {
        *i += 1;
        v.get(*i).cloned().unwrap_or_else(|| usage())
    };
    let khz = |s: String| -> f64 { s.parse::<f64>().unwrap_or_else(|_| usage()) * 1000.0 };
    while i < v.len() {
        match v[i].as_str() {
            "--spyserver" => a.spyserver = Some(next(&mut i)),
            "--iq" => a.iq = Some(next(&mut i)),
            "--iq-fs" => a.iq_fs = next(&mut i).parse().unwrap_or_else(|_| usage()),
            "--iq-centre" => a.iq_centre = khz(next(&mut i)),
            "--span" => a.span = (khz(next(&mut i)), khz(next(&mut i))),
            "--centre" => a.centre = Some(khz(next(&mut i))),
            "--gain" => a.gain = Some(next(&mut i).parse().unwrap_or_else(|_| usage())),
            "--realtime" => a.realtime = true,
            "--call" => a.call = next(&mut i).to_uppercase(),
            "--port" => a.port = next(&mut i).parse().unwrap_or_else(|_| usage()),
            "--model" => a.model = Some(next(&mut i)),
            "--float" => a.float = true,
            "--threads" => a.threads = Some(next(&mut i).parse().unwrap_or_else(|_| usage())),
            _ => usage(),
        }
        i += 1;
    }
    if a.spyserver.is_some() == a.iq.is_some() || a.span.0 >= a.span.1 {
        usage();
    }
    a
}

/// The model built in: the app's (H0b) as a `.dcwt`, run by distillcw-tiny in int8 unless
/// `float`.
fn builtin_model(float: bool) -> Result<std::sync::Arc<Model>, Error> {
    dcwt(include_bytes!("../../../../models/s3/h0/h0.dcwt"), float)
}

fn dcwt(blob: &[u8], float: bool) -> Result<std::sync::Arc<Model>, Error> {
    if float { Model::from_dcwt(blob) } else { Model::from_dcwt_int8(blob) }
}

struct Out {
    me: String,
    cluster: Option<Cluster>,
    spots: usize,
}

impl Out {
    fn spots(&mut self, v: Vec<Spot>) {
        for s in v {
            let l = dx_line(&self.me, &s, utc_hhmm());
            println!("{l}");
            if let Some(c) = &self.cluster {
                c.send(&l);
            }
            self.spots += 1;
        }
    }
}

/// Every 10 s on stderr: speed, channels, spots, loggers.
struct Status {
    t0: Instant,
    last: Instant,
    samples: usize,
}

impl Status {
    fn tick(&mut self, n: usize, fs: u32, sk: &Skimmer, out: &Out) {
        self.samples += n;
        if self.last.elapsed() >= Duration::from_secs(10) {
            self.last = Instant::now();
            let iq_s = self.samples as f64 / fs as f64;
            let loggers = out.cluster.as_ref().map(|c| c.clients().join(" ")).unwrap_or_default();
            eprintln!(
                "{:>6.0} s of IQ ({:.1}x real time), {} channels open, {} spots{}",
                iq_s,
                iq_s / self.t0.elapsed().as_secs_f64(),
                sk.channels(),
                out.spots,
                if loggers.is_empty() { String::new() } else { format!(", loggers: {loggers}") }
            );
        }
    }
}

/// The release ships this program twice on x86-64: built for plain x86-64 and, beside it as
/// `distillcw-skim-v3`, for x86-64-v3 (AVX2 and FMA everywhere: 10% faster, the same spots).
/// The plain one hands over to the other when the CPU has every x86-64-v3 feature, with the
/// same arguments (`DISTILLCW_V3=off` stays here).
#[cfg(target_arch = "x86_64")]
fn hand_over_to_v3() {
    if cfg!(target_feature = "avx2") || std::env::var("DISTILLCW_V3").is_ok_and(|v| v == "off") {
        return; // this is the v3 build, or asked not to
    }
    let v3 = ["avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "lzcnt", "movbe", "xsave"];
    let has = |f: &str| match f {
        "avx" => std::is_x86_feature_detected!("avx"),
        "avx2" => std::is_x86_feature_detected!("avx2"),
        "bmi1" => std::is_x86_feature_detected!("bmi1"),
        "bmi2" => std::is_x86_feature_detected!("bmi2"),
        "f16c" => std::is_x86_feature_detected!("f16c"),
        "fma" => std::is_x86_feature_detected!("fma"),
        "lzcnt" => std::is_x86_feature_detected!("lzcnt"),
        "movbe" => std::is_x86_feature_detected!("movbe"),
        "xsave" => std::is_x86_feature_detected!("xsave"),
        _ => false,
    };
    if !v3.iter().all(|f| has(f)) {
        return;
    }
    let Ok(me) = std::env::current_exe() else { return };
    let name = if cfg!(windows) { "distillcw-skim-v3.exe" } else { "distillcw-skim-v3" };
    let other = me.with_file_name(name);
    if !other.is_file() {
        return;
    }
    let mut cmd = std::process::Command::new(&other);
    cmd.args(std::env::args_os().skip(1));
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let e = cmd.exec(); // returns only on failure
        eprintln!("{}: {e}; going on here", other.display());
    }
    #[cfg(not(unix))]
    match cmd.status() {
        // Ctrl-C reaches both (one console); the plain one only waits
        Ok(st) => std::process::exit(st.code().unwrap_or(1)),
        Err(e) => eprintln!("{}: {e}; going on here", other.display()),
    }
}

fn main() -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    hand_over_to_v3();
    let a = args();
    let model = match &a.model {
        Some(p) => dcwt(&std::fs::read(p).map_err(|e| format!("{p}: {e}"))?, a.float)?,
        None => builtin_model(a.float)?,
    };
    let build = if cfg!(target_feature = "avx2") { ", x86-64-v3 build" } else { "" };
    eprintln!("model: {}{build}", if a.float { "float32".to_string() } else { format!("int8, {} products", distillcw_core::simd::name()) });
    let cluster = if a.port == 0 {
        None
    } else {
        let c = Cluster::start(&format!("0.0.0.0:{}", a.port), &format!("{}-#", a.call))?;
        eprintln!("spots on telnet port {}", c.port);
        Some(c)
    };
    let mut out = Out { me: format!("{}-#", a.call), cluster, spots: 0 };
    if let Some(path) = &a.iq {
        run_file(&a, path, model, &mut out)
    } else {
        run_spyserver(&a, model, &mut out)
    }
}

fn new_skimmer(a: &Args, model: std::sync::Arc<Model>, fs: u32, centre: f64) -> Result<Skimmer, Error> {
    let sk = Skimmer::new(model, Config::default(), fs, centre, a.span.0, a.span.1, distillcw_skim::threads(a.threads))?;
    let w = &sk.wide;
    eprintln!(
        "{} S/s at {:.3} MHz: {} sub-bands {:.1} Hz apart, {:.3}-{:.3} MHz, {} threads",
        fs,
        centre / 1e6,
        w.subs.len(),
        w.plan.spacing,
        (w.subs.first().unwrap().centre_hz - w.plan.spacing / 2.0) / 1e6,
        (w.subs.last().unwrap().centre_hz + w.plan.spacing / 2.0) / 1e6,
        distillcw_skim::threads(a.threads)
    );
    Ok(sk)
}

fn run_file(a: &Args, path: &str, model: std::sync::Arc<Model>, out: &mut Out) -> Result<(), Error> {
    use std::io::Read;
    let mut sk = new_skimmer(a, model, a.iq_fs, a.iq_centre)?;
    let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
    let block = a.iq_fs as usize / 10;
    let mut raw = vec![0u8; block * 8];
    let mut st = Status { t0: Instant::now(), last: Instant::now(), samples: 0 };
    let mut n = 0usize;
    loop {
        let mut got = 0;
        while got < raw.len() {
            let k = f.read(&mut raw[got..])?;
            if k == 0 {
                break;
            }
            got += k;
        }
        let x = to_complex(MSG_FLOAT_IQ, &raw[..got - got % 8]).unwrap();
        if x.is_empty() {
            break;
        }
        n += x.len();
        out.spots(sk.push(&x)?);
        st.tick(x.len(), a.iq_fs, &sk, out);
        if a.realtime {
            let due = st.t0 + Duration::from_secs_f64(n as f64 / a.iq_fs as f64);
            std::thread::sleep(due.saturating_duration_since(Instant::now()));
        }
        if got < raw.len() {
            break;
        }
    }
    out.spots(sk.flush()?);
    let secs = n as f64 / a.iq_fs as f64;
    eprintln!("{secs:.1} s of IQ in {:.1} s, {} spots", st.t0.elapsed().as_secs_f64(), out.spots);
    Ok(())
}

/// Reconnects for ever (after 5 s, then up to a minute between tries); the receiver keeps its
/// channels across a reconnect at the same rate and frequency.
fn run_spyserver(a: &Args, model: std::sync::Arc<Model>, out: &mut Out) -> Result<(), Error> {
    let stop = AtomicBool::new(false);
    let mut sk: Option<(u32, f64, Skimmer)> = None;
    let mut wait = Duration::from_secs(5);
    loop {
        match session(a, &model, &stop, &mut sk, out) {
            Ok(()) => return Ok(()),
            Err(e) => {
                eprintln!("{}: {e}; again in {} s", a.spyserver.as_deref().unwrap(), wait.as_secs());
                std::thread::sleep(wait);
                wait = (wait * 2).min(Duration::from_secs(60));
            }
        }
    }
}

fn session(a: &Args, model: &std::sync::Arc<Model>, stop: &AtomicBool, sk: &mut Option<(u32, f64, Skimmer)>, out: &mut Out) -> Result<(), Error> {
    let server = a.spyserver.as_deref().unwrap();
    let mut c = Conn::connect(server)?;
    let mut hello = PROTOCOL_VERSION.to_le_bytes().to_vec();
    hello.extend_from_slice(b"DistillCW skimmer");
    c.command(CMD_HELLO, &hello)?;
    let (mut dev, mut sync) = (None, None);
    while dev.is_none() || sync.is_none() {
        let m = c.read(stop)?;
        match m.kind {
            MSG_DEVICE_INFO => dev = Some(Device::parse(&m.body)),
            MSG_CLIENT_SYNC => sync = Some(Sync::parse(&m.body)),
            _ => {}
        }
    }
    let (dev, sync) = (dev.unwrap(), sync.unwrap());
    let centre = a.centre.unwrap_or((a.span.0 + a.span.1) / 2.0);
    // the lowest rate whose sub-bands reach the span (each within 0.45 of the rate)
    let reach = (a.span.1 - centre).max(centre - a.span.0) + 600.0;
    let &(dec, fs) = dev.rates.iter().find(|&&(_, r)| r as f64 * 0.45 >= reach).ok_or_else(|| format!("no rate of the device reaches {:.0} kHz from the centre", reach / 1e3))?;
    eprintln!(
        "{server}: device {} ({} kHz of band), {}control, centre {:.3} MHz",
        dev.kind,
        dev.bandwidth_hz / 1e3,
        if sync.can_control { "" } else { "no " },
        sync.device_hz / 1e6
    );
    if !sync.can_control && (centre - sync.device_hz).abs() + reach > dev.bandwidth_hz.min(fs as f64 * 8.0) / 2.0 {
        eprintln!("the server does not let this client tune: the span may lie outside its band");
    }
    c.set(SET_STREAMING_ENABLED, 0)?;
    c.set(SET_IQ_FORMAT, FORMAT_INT16)?;
    c.set(SET_IQ_FREQUENCY, centre as u32)?;
    if let (true, Some(g)) = (sync.can_control, a.gain) {
        c.set(SET_GAIN, g)?;
    }
    // CLIENT_SYNC comes on a change of decimation: step away and back (as mfsk-skimmer does)
    let other = if dec > dev.rates[0].0 { dec - 1 } else { dec + 1 };
    c.set(SET_IQ_DECIMATION, other)?;
    c.set(SET_IQ_DECIMATION, dec)?;
    // 3 dB of digital gain per decimation stage keeps the level in int16 (SDR++); the Airspy One
    // also makes up its device gain
    let dg = (dec as f32 * 3.01) as u32 + if dev.kind == DEVICE_AIRSPY_ONE { dev.max_gain.saturating_sub(a.gain.unwrap_or(sync.gain)) } else { 0 };
    c.set(SET_IQ_DIGITAL_GAIN, dg)?;
    c.set(SET_STREAMING_MODE, STREAM_MODE_IQ_ONLY)?;
    c.command(CMD_PING, &[])?;
    let mut iq_hz = centre;
    loop {
        let m = c.read(stop)?;
        match m.kind {
            MSG_CLIENT_SYNC => {
                let s = Sync::parse(&m.body);
                if s.iq_hz > 0.0 {
                    iq_hz = s.iq_hz;
                }
            }
            MSG_PONG => break,
            _ => {}
        }
    }
    if sk.as_ref().is_none_or(|(f, h, _)| *f != fs || *h != iq_hz) {
        *sk = Some((fs, iq_hz, new_skimmer(a, model.clone(), fs, iq_hz)?));
    }
    let skim = &mut sk.as_mut().unwrap().2;
    c.set(SET_STREAMING_ENABLED, 1)?;
    let mut st = Status { t0: Instant::now(), last: Instant::now(), samples: 0 };
    let mut seq: Option<u32> = None;
    loop {
        let m = c.read(stop)?;
        let Some(x) = to_complex(m.kind, &m.body) else { continue };
        if let Some(s) = seq
            && m.seq != s.wrapping_add(1)
        {
            eprintln!("IQ messages lost ({} to {})", s, m.seq);
        }
        seq = Some(m.seq);
        out.spots(skim.push(&x)?);
        st.tick(x.len(), fs, skim, out);
        // the decoders must keep up: a queue that grows means they do not
        if c.queued_bytes() > 8 << 20 {
            eprintln!("falling behind: {} MB of IQ queued", c.queued_bytes() >> 20);
        }
    }
}
