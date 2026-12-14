//! The many-rows int8 product ([`distillcw_tiny::set_dot_i8_rows`]): with a reference
//! kernel installed (one that checks the preconditions a SIMD kernel relies on: lengths and
//! strides in whole 16-byte blocks, 16-aligned, one block readable past the vector and the
//! last row), the int8 model gives bit for bit the log-probabilities it gives without one.
//!
//! Blobs: export/st120la.dcwt and export/st96la_c.dcwt (scripts/onnx_to_tiny.py).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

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

static CALLS: AtomicUsize = AtomicUsize::new(0);

/// What a SIMD kernel does, reads included: each row from its start to one block past `n`.
fn reference_rows(a: &[i8], b: &[i8], stride: usize, out: &mut [i32]) {
    let n = a.len();
    assert!(n > 0 && n % 16 == 0 && stride % 16 == 0 && !out.is_empty());
    assert_eq!((a.as_ptr() as usize | b.as_ptr() as usize) % 16, 0);
    let rows = out.len();
    assert!(b.len() >= (rows - 1) * stride + n + 16, "the last row has no spare block");
    // the block past the vector: the caller promised it is readable
    // SAFETY: as promised by dot_i8_rows' contract
    let _past = unsafe { std::ptr::read_volatile(a.as_ptr().add(n + 15)) };
    for (t, o) in out.iter_mut().enumerate() {
        let r = &b[t * stride..t * stride + n + 16];
        *o = a.iter().zip(&r[..n]).map(|(&x, &y)| x as i32 * y as i32).sum();
    }
    CALLS.fetch_add(1, Ordering::Relaxed);
}

fn logp(m: &Model, audio: &[f32]) -> (Vec<f32>, String) {
    let mut d = Decoder::new(m, Some(4.0));
    d.record_logp = Some(vec![]);
    for blk in audio.chunks(320) {
        d.push(blk);
    }
    d.flush();
    (d.record_logp.take().unwrap(), d.result())
}

#[test]
fn rows_kernel_gives_the_same_numbers() {
    let mut gap = cw("CQ CQ DE JA1ABC JA1ABC K", 25.0, 700.0, 0.5, 0.0, 10.0, 3);
    gap.extend(cw("JA1ABC DE K1XYZ 5NN TU", 28.0, 700.0, 9.0, 1.0, 10.0, 4));
    let clips = [cw("CQ CQ DE JA1ABC JA1ABC K", 25.0, 700.0, 0.7, 1.0, 30.0, 1), cw("TEST DE W1AW 599 TU", 22.0, 820.0, 1.3, 1.0, -8.0, 2), gap];
    let mut ran = 0;
    for path in [root().join("export/st120la.dcwt"), root().join("export/st96la_c.dcwt")] {
        if !path.exists() {
            eprintln!("skip: {} not found", path.display());
            continue;
        }
        ran += 1;
        let (w, n) = load_blob(&path);
        let blob = Blob::parse(bytes(&w, n)).unwrap();
        let mut m = Model::new(&blob).unwrap();
        m.quantize(Quant::All);
        assert!(m.quantize_attention());
        for audio in &clips {
            // the fallback first (no kernel installed yet in this test binary)
            let (a, ta) = logp(&m, audio);
            distillcw_tiny::set_dot_i8_rows(reference_rows);
            let before = CALLS.load(Ordering::Relaxed);
            let (b, tb) = logp(&m, audio);
            assert!(CALLS.load(Ordering::Relaxed) > before, "the fast path was never taken");
            distillcw_tiny::set_dot_i8_rows(unsafe_none());
            assert_eq!(ta, tb);
            assert_eq!(a.len(), b.len());
            assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "log-probs differ");
            eprintln!("{}: {:?} ({} frames, bit-identical)", path.file_name().unwrap().to_string_lossy(), tb, a.len() / 42);
        }
    }
    assert!(ran > 0, "no blob found");
}

/// Uninstall: the plain per-row loop (also a valid DotRows).
fn unsafe_none() -> distillcw_tiny::DotRows {
    fn plain(a: &[i8], b: &[i8], stride: usize, out: &mut [i32]) {
        for (t, o) in out.iter_mut().enumerate() {
            *o = distillcw_tiny::dot_i8_plain(a, &b[t * stride..t * stride + a.len()]);
        }
    }
    plain
}
