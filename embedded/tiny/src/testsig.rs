//! Deterministic test signals, the same on the host and on the device: CW keyed from text,
//! with white noise at a given SNR (the training definition: signal power while keyed
//! against noise in 2500 Hz).

use alloc::vec::Vec;

/// Deterministic CW: `text` at `wpm` and `f` Hz, `lead` s of noise before, `snr_db` against
/// noise in 2500 Hz (the training definition, signal power averaged while keyed).
pub fn cw(text: &str, wpm: f64, f: f64, lead: f64, tail: f64, snr_db: f64, seed: u64) -> Vec<f32> {
    const MORSE: &[(char, &str)] = &[
        ('A', ".-"), ('B', "-..."), ('C', "-.-."), ('D', "-.."), ('E', "."), ('F', "..-."), ('G', "--."),
        ('H', "...."), ('I', ".."), ('J', ".---"), ('K', "-.-"), ('L', ".-.."), ('M', "--"), ('N', "-."),
        ('O', "---"), ('P', ".--."), ('Q', "--.-"), ('R', ".-."), ('S', "..."), ('T', "-"), ('U', "..-"),
        ('V', "...-"), ('W', ".--"), ('X', "-..-"), ('Y', "-.--"), ('Z', "--.."), ('0', "-----"),
        ('1', ".----"), ('2', "..---"), ('3', "...--"), ('4', "....-"), ('5', "....."), ('6', "-...."),
        ('7', "--..."), ('8', "---.."), ('9', "----."), ('/', "-..-."), ('?', "..--.."),
    ];
    let fs = 3200.0;
    let unit = 1.2 / wpm;
    let mut key: Vec<bool> = Vec::new();
    let add = |on: bool, units: f64, key: &mut Vec<bool>| {
        for _ in 0..libm::round(units * unit * fs) as usize {
            key.push(on);
        }
    };
    add(false, lead / unit, &mut key);
    for (wi, word) in text.split(' ').enumerate() {
        if wi > 0 {
            add(false, 7.0, &mut key);
        }
        for (ci, c) in word.chars().enumerate() {
            if ci > 0 {
                add(false, 3.0, &mut key);
            }
            let code = MORSE.iter().find(|(k, _)| *k == c).unwrap().1;
            for (ei, e) in code.chars().enumerate() {
                if ei > 0 {
                    add(false, 1.0, &mut key);
                }
                add(true, if e == '.' { 1.0 } else { 3.0 }, &mut key);
            }
        }
    }
    add(false, tail / unit, &mut key);
    // 5 ms raised-cosine edges
    let edge = (0.005 * fs) as usize;
    let mut env = alloc::vec![0.0f64; key.len()];
    let mut a = 0.0f64;
    for (i, &k) in key.iter().enumerate() {
        a = if k { (a + 1.0 / edge as f64).min(1.0) } else { (a - 1.0 / edge as f64).max(0.0) };
        env[i] = 0.5 - 0.5 * libm::cos(core::f64::consts::PI * a);
    }
    // noise power in 2500 Hz for a unit-amplitude tone (power 0.5)
    let sigma = libm::sqrt(0.5 / libm::pow(10.0, snr_db / 10.0) * (fs / 2.0) / 2500.0);
    let mut s = seed;
    let mut gauss = || {
        let mut u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (u1, u2) = (u(), u());
        libm::sqrt(-2.0 * libm::log(u1)) * libm::cos(2.0 * core::f64::consts::PI * u2)
    };
    env.iter()
        .enumerate()
        .map(|(i, e)| (0.3 * (e * libm::sin(2.0 * core::f64::consts::PI * f * i as f64 / fs) + sigma * gauss())) as f32)
        .collect()
}

