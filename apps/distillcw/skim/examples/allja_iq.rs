//! The synthetic ALL JA band (`distillcw_skim::scene`) to a file, for `distillcw-skim --iq`:
//! `cargo run --release -p distillcw-skim --example allja_iq -- OUT.cf32 [MINUTES] [SEED] [RUNNERS]`.
//! 114 kS/s complex f32 centred on 7.030 MHz (`--iq-fs 114000 --iq-centre 7030`), and
//! `OUT.truth`: a line per station, `R|C CALL HZ SNR WPM FROM TO` (runner or caller, SNR in
//! 2500 Hz, seconds into the file).
use std::io::Write;

use distillcw_core::demo::Rng;
use distillcw_skim::scene::{Scene, SceneConfig};
use num_complex::Complex32;

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let out = a.get(1).expect("OUT.cf32");
    let minutes: f64 = a.get(2).map_or(5.0, |v| v.parse().unwrap());
    let seed: u64 = a.get(3).map_or(1, |v| v.parse().unwrap());
    let mut cfg = SceneConfig { seed, ..Default::default() };
    if let Some(n) = a.get(4) {
        cfg.runners = n.parse().unwrap();
    }
    let (rate, centre) = (114_000.0, 7_030_000.0);
    // the noise's RMS: +55 dB stays under full scale, as the stand-in server's int16 does
    let noise = 0.002f32;
    let mut s = Scene::new(cfg);
    let mut nr = Rng::new(seed ^ 0x5eed);
    let mut w = std::io::BufWriter::new(std::fs::File::create(out)?);
    let mut buf = vec![Complex32::new(0.0, 0.0); 11_400];
    let blocks = (minutes * 60.0 * 10.0) as usize;
    let t = std::time::Instant::now();
    for _ in 0..blocks {
        s.fill(rate, centre, &mut nr, &mut buf);
        for v in &buf {
            w.write_all(&(v.re * noise).to_le_bytes())?;
            w.write_all(&(v.im * noise).to_le_bytes())?;
        }
    }
    let mut tr = std::fs::File::create(format!("{}.truth", out.trim_end_matches(".cf32")))?;
    for st in s.truth() {
        writeln!(tr, "{}", st.line())?;
    }
    let runners = s.truth().iter().filter(|x| x.runner).count();
    eprintln!("{minutes} min, {runners} runners, {} callers, in {:.1} s", s.truth().len() - runners, t.elapsed().as_secs_f64());
    Ok(())
}
