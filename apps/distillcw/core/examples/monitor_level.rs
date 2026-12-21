//! How loud the web version's monitor gets: the demo's band and sidetone mixed as
//! `web/src/lib.rs` mixes them (0.16 and 0.15), before the page's volume; `--raw` without the
//! AGC (`monitor::Monitor`).
//!
//!     cargo run --release -p distillcw-core --example monitor_level -- [MINUTES] [SEED]
use distillcw_core::{decoder::Model, engine::{Config, Engine}, resample::Resampler, ui::DemoRun};

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let a: Vec<String> = std::env::args().collect();
    let minutes: f64 = a.get(1).map_or(3.0, |v| v.parse().unwrap());
    let seed: u64 = a.get(2).map_or(1, |v| v.parse().unwrap());
    let raw = a.iter().any(|v| v == "--raw");
    let model = Model::from_dcwt_int8(include_bytes!("../../../../models/s3/h0/h0.dcwt"))?;
    for (name, few, contest) in [("pileup", false, false), ("single", true, false), ("contest", false, true)] {
        let mut d = DemoRun::new(seed, 2.0, 28.0, few, contest, "JL1NIE", vec![], String::new());
        let band = DemoRun::band(few || contest);
        let mut e = Engine::new(model.clone(), Config { lo: band.0, hi: band.1, ..Config::default() });
        if d.few {
            e.set_single_auto();
        }
        let mut rs = Resampler::new(distillcw_core::FS as f64);
        let mut mix = distillcw_core::monitor::Monitor::new(0.16, 0.15);
        let (mut n, mut peaks, mut over05, mut over1, mut side_peak) = (0usize, vec![], 0usize, 0usize, 0f32);
        while (n as f64) < minutes * 60.0 * distillcw_core::FS as f64 {
            let (x, side) = d.audio();
            let m: Vec<f32> = if raw { x.iter().zip(&side).map(|(a, b)| 0.16 * a + 0.15 * b).collect() } else { mix.mix(&x, &side) };
            for blk in m.chunks(320) {
                peaks.push(blk.iter().fold(0f32, |p, v| p.max(v.abs())));
            }
            over05 += m.iter().filter(|v| v.abs() > 0.5).count();
            over1 += m.iter().filter(|v| v.abs() > 1.0).count();
            side_peak = side.iter().fold(side_peak, |p, v| p.max(0.15 * v.abs()));
            n += x.len();
            e.push(&rs.process(&x))?;
            d.listen(&mut e)?;
        }
        peaks.sort_by(f32::total_cmp);
        let q = |p: f64| peaks[((peaks.len() - 1) as f64 * p) as usize];
        println!("{name:8} 0.1 s peaks: p50 {:.2} p90 {:.2} p99 {:.2} max {:.2}; samples over 0.5 {:.2}%, over 1.0 {:.2}%; sidetone peak {:.2}",
            q(0.5), q(0.9), q(0.99), q(1.0), 100.0 * over05 as f64 / n as f64, 100.0 * over1 as f64 / n as f64, side_peak);
    }
    Ok(())
}
