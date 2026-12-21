//! Single mode, listening only (`Config::single_switch`): our own transmission is seen in the
//! receiver's audio (muted, or our sidetone alone), the station we work is kept through it and
//! through its answer, while another station keeps sending elsewhere; a strong station pulling
//! the AGC down is not taken for our transmission.

use std::f64::consts::PI;
use std::path::PathBuf;

use distillcw_core::decoder::Model;
use distillcw_core::demo::{envelope, Keying, Rng};
use distillcw_core::engine::{Config, Engine};

const FS: f64 = distillcw_core::FS as f64;

fn model() -> std::sync::Arc<Model> {
    let p = std::env::var_os("DISTILLCW_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../models/s3/h0/h0.dcwt"));
    // as the app runs it
    Model::load_as(p, false).unwrap()
}

/// `text` keyed at `wpm` from `t0` s: (start sample, envelope).
fn keyed(r: &mut Rng, text: &str, wpm: f64, t0: f64) -> (usize, Vec<f32>) {
    let (env, _) = envelope(r, text, &Keying::exact(wpm));
    ((t0 * FS) as usize, env)
}

fn add_tone(x: &mut [f32], (start, env): &(usize, Vec<f32>), f: f64, amp: f32) {
    for (i, &e) in env.iter().enumerate() {
        if let Some(v) = x.get_mut(start + i) {
            *v += amp * e * (2.0 * PI * f * (start + i) as f64 / FS).sin() as f32;
        }
    }
}

enum Ours {
    Muted,
    Sidetone,
}

/// A at 700 Hz calls CQ; B at 1000 Hz sends now and then; 1.5 s after A's CQ ends we answer
/// (muted, maybe with our sidetone at 700 Hz), and 0.8 s after we stop A answers. Returns, per
/// 0.5 s, (t, sending, locked frequency), A's channel text and the times (our start, our end,
/// the end of A's answer).
fn qso(ours: Ours) -> (Vec<(f64, bool, Option<f64>)>, String, (f64, f64, f64)) {
    let mut r = Rng::new(7);
    let a1 = keyed(&mut r, "CQ CQ DE JA1ABC K", 24.0, 2.0);
    let a1_end = 2.0 + a1.1.len() as f64 / FS;
    let mine = keyed(&mut r, "JA1ABC DE JL1NIE K", 24.0, a1_end + 1.5);
    let mine_end = (mine.0 + mine.1.len()) as f64 / FS;
    let a2 = keyed(&mut r, "JL1NIE 5NN TU", 24.0, mine_end + 0.8);
    let a2_end = (a2.0 + a2.1.len()) as f64 / FS;
    let n = ((a2_end + 4.0) * FS) as usize;
    let mut x: Vec<f32> = (0..n).map(|_| r.normal() as f32).collect();
    let mut t0 = 3.0;
    while t0 < a2_end {
        let b = keyed(&mut r, "TEST K1XYZ", 22.0, t0);
        add_tone(&mut x, &b, 1000.0, 0.5);
        t0 += 5.0;
    }
    add_tone(&mut x, &a1, 700.0, 0.6);
    add_tone(&mut x, &a2, 700.0, 0.6);
    // our transmission: the receiver is muted (a little hiss), maybe with our sidetone
    let (s0, s1) = (mine.0 - (0.05 * FS) as usize, mine.0 + mine.1.len() + (0.05 * FS) as usize);
    for v in x[s0..s1].iter_mut() {
        *v *= 1e-3;
    }
    if let Ours::Sidetone = ours {
        add_tone(&mut x, &mine, 700.0, 0.5);
    }
    let mut e = Engine::new(model(), Config { lo: 300.0, hi: 1200.0, single_switch: Some(1.2), ..Config::default() });
    e.set_single_auto();
    let mut trace = vec![];
    let mut text = String::new();
    for (k, b) in x.chunks(320).enumerate() {
        e.push(b).unwrap();
        if k % 5 == 4 {
            trace.push((e.t(), e.sending(), e.channels.first().map(|c| c.f)));
        }
        for c in &e.channels {
            if (c.f - 700.0).abs() < 25.0 {
                text = c.text_lines().join(" / ");
            }
        }
    }
    (trace, text, (mine.0 as f64 / FS, mine_end, a2_end))
}

fn check(name: &str, ours: Ours) {
    let (trace, text, (start, end, a_end)) = qso(ours);
    for (t, s, f) in &trace {
        println!("{name} {t:5.1} {} {}", if *s { "TX" } else { "  " }, f.map_or("-".into(), |f| format!("{f:.0}")));
    }
    println!("{name}: ours {start:.1}-{end:.1} s, A's answer ends {a_end:.1} s; A's channel: {text}");
    // our transmission seen within 1.1 s of its start (0.5 s of low floor, 0.5 s steps here)
    // and no more 1.1 s after its end
    let tx: Vec<f64> = trace.iter().filter(|x| x.1).map(|x| x.0).collect();
    assert!(!tx.is_empty(), "{name}: our transmission not seen");
    assert!(tx[0] <= start + 1.1 && *tx.last().unwrap() <= end + 1.1, "{name}: seen {tx:?}");
    // once it is seen, the decoder is on A to the end of A's answer
    for (t, _, f) in trace.iter().filter(|x| x.0 >= tx[0] && x.0 <= a_end) {
        assert!(f.is_some_and(|f| (f - 700.0).abs() < 25.0), "{name}: at {t:.1} s on {f:?}, not A");
    }
    assert!(text.contains("5NN"), "{name}: A's answer not copied: {text}");
}

#[test]
fn keeps_the_station_through_our_transmission_muted() {
    check("muted", Ours::Muted);
}

#[test]
fn keeps_the_station_through_our_transmission_sidetone() {
    check("sidetone", Ours::Sidetone);
}

/// A strong station (S9+) with AGC FAST: the band's noise drops while it keys and recovers
/// slowly in its gaps, so a long word can be taken for our own transmission (the floor alone
/// cannot tell it from our sidetone). That must do no harm: the station is copied as it is with
/// the detection off.
#[test]
fn strong_station_with_agc_is_copied_as_without_tx_detection() {
    let mut r = Rng::new(9);
    let n = (20.0 * FS) as usize;
    let noise: Vec<f32> = (0..n).map(|_| r.normal() as f32).collect();
    let mut sig = vec![0.0f32; n];
    // long characters (0 and J) give the AGC the longest pulls
    let s = keyed(&mut r, "CQ CQ DE JA0JJJ JA0JJJ 5NN 000 K", 22.0, 1.0);
    add_tone(&mut sig, &s, 800.0, 300.0);
    // AGC: gain = min(1, ref / level), attack at once, decay 0.3 s (IC-705 FAST)
    let (reff, decay) = (3.0f32, (-1.0 / (0.3 * FS)).exp() as f32);
    let mut level = 0.0f32;
    let x: Vec<f32> = noise
        .iter()
        .zip(&sig)
        .map(|(&a, &b)| {
            let v = a + b;
            level = (v.abs()).max(level * decay);
            v * (reff / level.max(reff))
        })
        .collect();
    let run = |switch: Option<f64>| {
        let mut e = Engine::new(model(), Config { lo: 300.0, hi: 1200.0, single_switch: switch, ..Config::default() });
        e.set_single_auto();
        let mut seen = vec![];
        for b in x.chunks(320) {
            e.push(b).unwrap();
            if e.sending() {
                seen.push(e.t());
            }
        }
        e.flush().unwrap();
        let text: Vec<String> = e.channels.iter().chain([].iter()).map(|c| c.text_lines().join(" / ")).collect();
        let closed: Vec<String> = e.closed.iter().map(|c| c.text.clone()).collect();
        (seen, [closed, text].concat().join(" | "))
    };
    let (seen, with) = run(Some(1.2));
    let (_, without) = run(None);
    println!("agc: taken for our transmission at {seen:?}\n  with detection:    {with}\n  without detection: {without}");
    assert_eq!(with, without);
}

/// A strong station calling CQ almost without a pause: its carrier bins' lower quartile was its
/// own level, so the receive spectrum's loudest "noise" was the station (at +50 dB its skirt,
/// ±90 Hz), the passband only that, and every gap of its keying a 40 dB drop of the floor, taken
/// for our transmission and filled with noise over the station (+30 dB was copied as `CQ UEST
/// 2HAY 1H6OAY`). It must be copied as it is sent, in both modes.
#[test]
fn strong_station_is_not_taken_for_our_transmission() {
    for snr in [30.0f64, 50.0] {
        let mut r = Rng::new(11);
        let n = (30.0 * FS) as usize;
        let mut x: Vec<f32> = (0..n).map(|_| r.normal() as f32).collect();
        let mut t0 = 1.0;
        while t0 < 26.0 {
            let s = keyed(&mut r, "CQ TEST JH6OAY JH6OAY", 33.0, t0);
            t0 += s.1.len() as f64 / FS + 0.3;
            // A²/2 over the noise in 2500 Hz (unit variance over FS/2)
            add_tone(&mut x, &s, 800.0, (2.0 * 10f64.powf(snr / 10.0) * 2500.0 / (FS / 2.0)).sqrt() as f32);
        }
        for single in [false, true] {
            let mut e = Engine::new(model(), Config { lo: 300.0, hi: 1200.0, ..Config::default() });
            if single {
                e.set_single(800.0).unwrap();
            }
            for b in x.chunks(320) {
                e.push(b).unwrap();
            }
            e.flush().unwrap();
            let text: String = e.channels.iter().map(|c| c.text_lines().join(" ")).collect::<Vec<_>>().join(" | ");
            println!("{snr} dB, single {single}: {text}");
            assert_eq!(e.channels.len(), 1, "one station, one channel");
            assert!(text.contains("CQ TEST JH6OAY JH6OAY CQ TEST JH6OAY JH6OAY CQ TEST JH6OAY JH6OAY"), "{snr} dB: {text}");
        }
    }
}
