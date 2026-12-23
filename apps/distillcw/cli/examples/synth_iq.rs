//! A synthetic wideband CW band as complex IQ (raw interleaved f32, little endian) and its truth.
//!
//! `cargo run --release --example synth_iq -- OUT.cf32 [SECONDS] [SIGNALS] [SEED]`
//! writes OUT.cf32 (114 kS/s centred on 7.030 MHz) and OUT.truth (one line per signal: Hz, SNR dB
//! in 2500 Hz, wpm, text). Signals are spread over 7.000-7.060 MHz; a few sit on the boundaries
//! between the wideband receiver's sub-bands (`distillcw_core::wide`), where one could be lost or
//! decoded twice.

use std::io::Write;

const FS: f64 = 114_000.0;
const CENTRE: f64 = 7_030_000.0;

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (a, b) = (self.u().max(1e-300), self.u());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }
    fn below(&mut self, n: usize) -> usize {
        (self.u() * n as f64) as usize % n
    }
}

fn morse(c: char) -> &'static str {
    match c {
        'A' => ".-", 'B' => "-...", 'C' => "-.-.", 'D' => "-..", 'E' => ".", 'F' => "..-.", 'G' => "--.", 'H' => "....",
        'I' => "..", 'J' => ".---", 'K' => "-.-", 'L' => ".-..", 'M' => "--", 'N' => "-.", 'O' => "---", 'P' => ".--.",
        'Q' => "--.-", 'R' => ".-.", 'S' => "...", 'T' => "-", 'U' => "..-", 'V' => "...-", 'W' => ".--", 'X' => "-..-",
        'Y' => "-.--", 'Z' => "--..", '0' => "-----", '1' => ".----", '2' => "..---", '3' => "...--", '4' => "....-",
        '5' => ".....", '6' => "-....", '7' => "--...", '8' => "---..", '9' => "----.", '/' => "-..-.", '?' => "..--..",
        _ => "",
    }
}

/// On/off in dits for `text`, then a pause of `gap` dits.
fn dits(text: &str, gap: usize) -> Vec<bool> {
    let mut v = vec![];
    for w in text.split_whitespace() {
        for c in w.chars() {
            for s in morse(c).chars() {
                v.extend(std::iter::repeat_n(true, if s == '.' { 1 } else { 3 }));
                v.push(false);
            }
            v.extend([false, false]);
        }
        v.extend([false; 4]);
    }
    v.extend(std::iter::repeat_n(false, gap));
    v
}

fn call(r: &mut Rng) -> String {
    let pre = ["K", "W", "N", "JA", "JH", "JR", "DL", "G", "VK", "UA", "BY", "HL", "W", "K"];
    let p = pre[r.below(pre.len())];
    if p.starts_with('J') {
        let seed = r.below(1 << 30) as u64;
        return distillcw_core::contest::ja_call(&mut distillcw_core::demo::Rng::new(seed)).0;
    }
    let n = 1 + r.below(3);
    let s: String = (0..n).map(|_| (b'A' + r.below(26) as u8) as char).collect();
    format!("{p}{}{s}", r.below(10))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = a.get(1).expect("OUT.cf32");
    let secs: f64 = a.get(2).map_or(60.0, |s| s.parse().unwrap());
    let nsig: usize = a.get(3).map_or(30, |s| s.parse().unwrap());
    let mut r = Rng(a.get(4).map_or(1, |s| s.parse().unwrap()) * 0x9e37_79b9_7f4a_7c15 | 1);
    let n = (secs * FS) as usize;
    // sub-band spacing as distillcw_core::wide plans it for 114 kS/s (M = 96)
    let spacing = FS / 96.0;
    struct Sig {
        f: f64,
        amp: f64,
        wpm: f64,
        key: Vec<bool>,
        dit: f64,
        ph: f64,
    }
    let mut sigs = vec![];
    let mut truth = String::new();
    for i in 0..nsig {
        // every fourth on a sub-band boundary (±15 Hz), the rest anywhere in 7.000-7.060 MHz
        let f = if i % 4 == 0 {
            let b = r.below(50) as f64 - 25.0;
            CENTRE + (b + 0.5) * spacing + r.u() * 30.0 - 15.0
        } else {
            7_000_000.0 + 1000.0 + r.u() * 58_000.0
        };
        let snr = -3.0 + r.u() * 23.0;
        let wpm = 18.0 + r.u() * 17.0;
        let c = call(&mut r);
        let text = if r.u() < 0.5 { format!("CQ TEST {c} {c}") } else { format!("CQ CQ DE {c} {c} K") };
        // power of A·e^{jωt} is A²; noise (unit complex) has 2500/FS of it in 2500 Hz
        let amp = (10f64.powf(snr / 10.0) * 2500.0 / FS).sqrt();
        let dit = 1.2 / wpm;
        let mut key = vec![];
        let start = (r.u() * 8.0 / dit) as usize;
        key.extend(std::iter::repeat_n(false, start));
        while (key.len() as f64) * dit < secs {
            key.extend(dits(&text, 6 + r.below(20)));
        }
        truth.push_str(&format!("{f:.1} {snr:.1} {wpm:.1} {text}\n"));
        sigs.push(Sig { f, amp, wpm, key, dit, ph: r.u() * std::f64::consts::TAU });
    }
    let mut buf: Vec<u8> = Vec::with_capacity(n * 8);
    let ramp = 0.005; // 5 ms raised-cosine edges
    let mut on = vec![0.0f64; sigs.len()];
    for k in 0..n {
        let t = k as f64 / FS;
        let (mut i, mut q) = (r.normal() * 0.5f64.sqrt(), r.normal() * 0.5f64.sqrt());
        for (j, s) in sigs.iter_mut().enumerate() {
            let d = (t / s.dit) as usize;
            let want = s.key.get(d).copied().unwrap_or(false);
            let step = 1.0 / (ramp * FS);
            on[j] = if want { (on[j] + step).min(1.0) } else { (on[j] - step).max(0.0) };
            if on[j] > 0.0 {
                let g = 0.5 - 0.5 * (std::f64::consts::PI * on[j]).cos();
                let ph = s.ph + std::f64::consts::TAU * (s.f - CENTRE) * t;
                i += s.amp * g * ph.cos();
                q += s.amp * g * ph.sin();
            }
            let _ = s.wpm;
        }
        buf.extend_from_slice(&(i as f32).to_le_bytes());
        buf.extend_from_slice(&(q as f32).to_le_bytes());
    }
    std::fs::File::create(out).unwrap().write_all(&buf).unwrap();
    let tpath = format!("{}.truth", out.trim_end_matches(".cf32"));
    std::fs::write(&tpath, truth).unwrap();
    eprintln!("{} s, {} signals: {out}, {tpath}", secs, sigs.len());
}
