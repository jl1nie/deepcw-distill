//! The resampler against distillcw-core's (the desktop app's), for the IC-705's rates.

use distillcw_tiny::resample::Resampler;

#[test]
fn matches_core() {
    for fs in [8000.0, 48000.0] {
        // a tone and some noise, fed in blocks of odd sizes
        let mut seed = 1u32;
        let x: Vec<f32> = (0..(fs as usize * 3))
            .map(|n| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (2.0 * std::f64::consts::PI * 700.0 * n as f64 / fs).sin() as f32 * 0.5 + (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect();
        let mut a = Resampler::new(fs);
        let mut b = distillcw_core::resample::Resampler::new(fs);
        let (mut ya, mut yb) = (Vec::new(), Vec::new());
        let mut i = 0;
        for (k, n) in [160usize, 37, 999, 1, 320, 4801].iter().cycle().enumerate() {
            if i >= x.len() || k > 10_000 {
                break;
            }
            let blk = &x[i..(i + n).min(x.len())];
            a.process(blk, &mut ya);
            yb.extend(b.process(blk));
            i += n;
        }
        assert_eq!(ya.len(), yb.len(), "{fs}");
        let d = ya.iter().zip(&yb).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
        println!("{fs} Hz: {} samples out, max difference {d:e}", ya.len());
        assert!(d < 1e-6, "{fs}: {d}");
        assert!((ya.len() as f64 - x.len() as f64 * 3200.0 / fs).abs() < 2.0);
    }
}
