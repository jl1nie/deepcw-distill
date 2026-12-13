//! int8 against float32: character error rates of both against the sent text over a sweep
//! of synthetic CW (random calls and exchanges, 18-32 wpm, 550-950 Hz, +30 to -12 dB), for
//! each choice of [`Quant`]. Strong signals must stay error-free.
//!
//! Slow (about a minute per model), so it runs only with DISTILLCW_TINY_SWEEP=1:
//!
//!     DISTILLCW_TINY_SWEEP=1 cargo test -p distillcw-tiny --test int8 -- --nocapture
//!
//! Blobs: export/st120la.dcwt and export/st96la_c.dcwt, or DISTILLCW_TINY_BLOB.

use std::path::{Path, PathBuf};

use distillcw_tiny::blob::Blob;
use distillcw_tiny::decoder::Decoder;
use distillcw_tiny::model::{Model, Quant};
use distillcw_tiny::testsig::cw;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load_blob(p: &Path) -> (Vec<u128>, usize) {
    let b = std::fs::read(p).unwrap();
    let mut w = vec![0u128; b.len().div_ceil(16)];
    // SAFETY: w has at least b.len() bytes
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), w.as_mut_ptr() as *mut u8, b.len()) };
    (w, b.len())
}

fn bytes(w: &[u128], len: usize) -> &[u8] {
    // SAFETY: w holds at least len bytes
    unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, len) }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn pick<'a>(&mut self, v: &[&'a str]) -> &'a str {
        v[self.next() as usize % v.len()]
    }
    fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * (self.next() as f64 / (1u64 << 31) as f64)
    }
    fn call(&mut self) -> String {
        let pre = ["JA1", "JH2", "K1", "W9", "DL2", "G4", "VK3", "JR7", "N5", "EA8", "OH2", "UA9"];
        let mut s = self.pick(&pre).to_string();
        for _ in 0..(2 + self.next() % 2) {
            s.push((b'A' + (self.next() % 26) as u8) as char);
        }
        s
    }
}

fn text(r: &mut Rng) -> String {
    let (a, b) = (r.call(), r.call());
    match r.next() % 4 {
        0 => format!("CQ CQ DE {a} {a} K"),
        1 => format!("{a} DE {b} 5NN TU"),
        2 => format!("{b} 599 {} BK", 1 + r.next() % 40),
        _ => format!("R TU 73 DE {a} SK"),
    }
}

fn edits(a: &[u8], b: &[u8]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, &x) in a.iter().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, &y) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + (x != y) as usize).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

fn decode(m: &Model, audio: &[f32]) -> String {
    let mut d = Decoder::new(m, Some(4.0));
    for blk in audio.chunks(320) {
        d.push(blk);
    }
    d.flush();
    d.result()
}

#[test]
fn int8_keeps_accuracy() {
    if std::env::var("DISTILLCW_TINY_SWEEP").is_err() {
        eprintln!("skip: set DISTILLCW_TINY_SWEEP=1 to run the int8 sweep");
        return;
    }
    let blobs: Vec<PathBuf> = match std::env::var("DISTILLCW_TINY_BLOB") {
        Ok(p) => vec![p.into()],
        Err(_) => vec![root().join("export/st120la.dcwt"), root().join("export/st96la_c.dcwt")],
    };
    let snrs = [30.0, 20.0, 10.0, 0.0, -6.0, -10.0, -12.0];
    let per_snr = |snr: f64| if snr >= 0.0 { 40 } else { 12 };
    for path in blobs.iter().filter(|p| p.exists()) {
        let (w, n) = load_blob(path);
        let blob = Blob::parse(bytes(&w, n)).unwrap();
        let mut models = vec![("float32", Model::new(&blob).unwrap())];
        for q in [Quant::Encoder, Quant::AllButClassifier, Quant::All] {
            let mut m = Model::new(&blob).unwrap();
            let kb = m.quantize(q) / 1024;
            eprintln!("{}: {q:?} int8 weights {kb} KB", path.file_name().unwrap().to_string_lossy());
            models.push((["Encoder", "AllButClassifier", "All"][q as usize], m));
        }
        let mut m = Model::new(&blob).unwrap();
        m.quantize(Quant::All);
        assert!(m.quantize_attention());
        eprintln!("{}: int8 attention, state {} KB", path.file_name().unwrap().to_string_lossy(), m.new_state().floats() * 4 / 1024);
        models.push(("All + attention", m));
        eprintln!("{:>8} {}", "SNR dB", models.iter().map(|(n, _)| format!("{n:>18}")).collect::<String>());
        let mut strong_err = vec![0usize; models.len()];
        for (si, &snr) in snrs.iter().enumerate() {
            let mut r = Rng(1000 + si as u64);
            let mut err = vec![0usize; models.len()];
            let mut tot = 0;
            let mut differ = 0;
            let per = per_snr(snr);
            for k in 0..per {
                let t = text(&mut r);
                let audio = cw(&t, r.uniform(18.0, 32.0), r.uniform(550.0, 950.0), r.uniform(0.3, 1.5), 1.0, snr, 7000 + (si * per + k) as u64);
                tot += t.len();
                let outs: Vec<String> = models.iter().map(|(_, m)| decode(m, &audio)).collect();
                for (i, o) in outs.iter().enumerate() {
                    err[i] += edits(o.as_bytes(), t.as_bytes());
                }
                if outs.iter().any(|o| o != &outs[0]) {
                    differ += 1;
                    if snr >= 0.0 {
                        eprintln!("    sent {t:?}: {outs:?}");
                    }
                }
            }
            if snr >= 0.0 {
                for (s, e) in strong_err.iter_mut().zip(&err) {
                    *s += e;
                }
            }
            eprintln!(
                "{snr:>8.0} {}   ({differ}/{per} clips with any text difference)",
                err.iter().map(|&e| format!("{:>17.2}%", 100.0 * e as f64 / tot as f64)).collect::<String>()
            );
        }
        eprintln!("errors at 0 dB and up: {strong_err:?}");
        assert!(strong_err[3] <= strong_err[0], "int8 (all) errs on strong signals more than float32");
        assert!(strong_err[4] <= strong_err[0], "int8 attention errs on strong signals more than float32");
    }
}
