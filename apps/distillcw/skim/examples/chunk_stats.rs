//! How many of the decoder's chunks carry no signal: runs a recording through the skimmer's
//! wideband receiver and, for every channel's every chunk (32 input frames, 0.48 s), takes the
//! largest value of the decoder's own input (log1p(|X| / noise)) and counts the characters the
//! decoder put out for it. For a few thresholds: the share of chunks a gate would skip (its own
//! and both neighbours under the threshold) and the share of characters in them.
//!
//!     cargo run --release -p distillcw-skim --example chunk_stats -- FILE.cf32 MODEL.dcwt [THREADS]

use distillcw_core::decoder::Model;
use distillcw_core::engine::Config;
use distillcw_skim::Skimmer;
use num_complex::Complex32;
use std::collections::HashMap;

const CHUNK: u64 = 32; // input frames per chunk
const OUT_CHUNK: i64 = 16; // output frames per chunk

#[derive(Default)]
struct Ch {
    seen: u64,           // spec frames taken
    max: Vec<f32>,       // per chunk, the largest input value
    chars: Vec<u32>,     // per chunk, characters put out (spaces not counted)
    cur: f32,
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1])?;
    let model = Model::load(&a[2])?;
    let threads: usize = a.get(3).map_or(4, |v| v.parse().unwrap());
    let iq: Vec<Complex32> = bytes.chunks_exact(8)
        .map(|b| Complex32::new(f32::from_le_bytes(b[..4].try_into().unwrap()), f32::from_le_bytes(b[4..].try_into().unwrap())))
        .collect();
    let mut sk = Skimmer::new(model, Config::default(), 114_000, 7_030_000.0, 7_000_000.0, 7_060_000.0, threads)?;
    let mut chans: HashMap<(usize, u64), Ch> = HashMap::new();
    let mut done: Vec<Ch> = vec![];
    for blk in iq.chunks(11_400) {
        sk.wide.push(blk, threads)?;
        let mut open = std::collections::HashSet::new();
        for (i, s) in sk.wide.subs.iter_mut().enumerate() {
            for ch in s.engine.channels.iter_mut() {
                open.insert((i, ch.id));
                let c = chans.entry((i, ch.id)).or_default();
                let new = (ch.dec.spec_count - c.seen) as usize;
                let rows = &ch.dec.spec_out[ch.dec.spec_out.len() - new..];
                for r in rows {
                    c.cur = r.iter().copied().fold(c.cur, f32::max);
                    c.seen += 1;
                    if c.seen % CHUNK == 0 {
                        c.max.push(c.cur);
                        c.cur = 0.0;
                    }
                }
                for e in ch.dec.events.as_mut().map(std::mem::take).unwrap_or_default() {
                    if e.ch.trim().is_empty() {
                        continue;
                    }
                    let k = (e.frame / OUT_CHUNK).max(0) as usize;
                    if c.chars.len() <= k {
                        c.chars.resize(k + 1, 0);
                    }
                    c.chars[k] += 1;
                }
            }
        }
        let gone: Vec<_> = chans.keys().filter(|k| !open.contains(k)).copied().collect();
        for k in gone {
            done.push(chans.remove(&k).unwrap());
        }
    }
    done.extend(chans.into_values());

    let total: usize = done.iter().map(|c| c.max.len()).sum();
    let chars: u32 = done.iter().map(|c| c.chars.iter().sum::<u32>()).sum();
    println!("{} channels, {} chunks, {} characters", done.len(), total, chars);
    // the distribution of chunk maxima
    let mut all: Vec<f32> = done.iter().flat_map(|c| c.max.iter().copied()).collect();
    all.sort_by(f32::total_cmp);
    let q = |p: f64| all[((all.len() - 1) as f64 * p) as usize];
    println!("chunk max: p10 {:.2} p25 {:.2} p50 {:.2} p75 {:.2} p90 {:.2}", q(0.1), q(0.25), q(0.5), q(0.75), q(0.9));
    for thr in [1.5f32, 2.0, 2.5, 3.0, 3.5, 4.0] {
        let (mut skip, mut lost) = (0usize, 0u32);
        for c in &done {
            let n = c.max.len();
            for k in 0..n {
                let lo = k.saturating_sub(1);
                let hi = (k + 1).min(n - 1);
                if c.max[lo..=hi].iter().all(|&m| m < thr) {
                    skip += 1;
                    lost += c.chars.get(k).copied().unwrap_or(0);
                }
            }
        }
        println!("threshold {thr:.1}: {:.1}% of chunks skipped, {:.2}% of characters in them ({lost})",
            100.0 * skip as f64 / total as f64, 100.0 * lost as f64 / chars as f64);
    }
    Ok(())
}
