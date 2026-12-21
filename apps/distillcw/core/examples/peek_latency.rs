//! How soon a station's last characters are out after he stops: the decoder as it is, and with
//! `StreamingDecoder::peek` (the rest taken for noise) once his carrier has been off `GATE` of
//! his own units (`StreamingDecoder::keying`). Synthetic contest transmissions
//! (distillcw-tiny's `testsig::cw`), the app's model in int8, audio pushed a frame (15 ms) at a
//! time.
//!
//!     PEEK_GATE=2 cargo run --release -p distillcw-core --example peek_latency
//!
//! `PEEK_SHOW=1` prints every peek that is not the final copy (after he stops) or not a prefix
//! of it (while he sends).
use distillcw_core::decoder::{Model, StreamingDecoder};
use distillcw_tiny::testsig::cw;

fn norm(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() { f64::NAN } else { v[v.len() / 2] }
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let model = Model::from_dcwt_int8(include_bytes!("../../../../models/s3/h0/h0.dcwt"))?;
    let fs = distillcw_core::FS as f64;
    let gate: f64 = std::env::var("PEEK_GATE").map_or(2.0, |v| v.parse().unwrap());
    let show = std::env::var("PEEK_SHOW").is_ok();
    let calls = ["JA1ABC", "JH4UTP", "7N3XYZ", "JR6QWE", "JE1KLM", "JF2OPQ", "JQ8RST", "JK3UVW"];
    let tail = 2.5;
    let hop = 48;
    println!("gate: carrier off {gate} of his units");
    println!("{:>4} {:>4}  {:>9} {:>9} {:>9}  {:>9}  {:>10}", "SNR", "wpm", "as is (s)", "open (s)", "peek (s)", "right", "unit est.");
    let (mut all_n, mut all_p, mut right, mut tot, mut sends, mut wrong) = (vec![], vec![], 0, 0, 0usize, 0usize);
    for snr in [20.0, 8.0, 2.0] {
        for wpm in [12.0, 18.0, 25.0, 32.0, 40.0] {
            let (mut ln, mut lo, mut lp, mut ok, mut n, mut ratio) = (vec![], vec![], vec![], 0, 0, vec![]);
            for (k, call) in calls.iter().enumerate() {
                let text = match k % 3 {
                    0 => format!("CQ TEST {call} {call} TEST"),
                    1 => format!("TU {call} TEST"),
                    _ => format!("{call} 5NN 13M"),
                };
                let seed = (snr as u64) * 1000 + wpm as u64 * 10 + k as u64;
                let x = cw(&text, wpm, 700.0, 0.8, tail, snr, seed);
                let t_end = x.len() as f64 / fs - tail;
                // what the decoder ends with
                let mut d = StreamingDecoder::new(model.clone(), None);
                for b in x.chunks(320) {
                    d.push(b)?;
                }
                d.flush()?;
                let fin = d.result();
                // again, a frame at a time
                let mut d = StreamingDecoder::new(model.clone(), None);
                let (mut t_n, mut t_o, mut t_p, mut at_open) = (None, None, None, None);
                for (i, b) in x.chunks(hop).enumerate() {
                    d.push(b)?;
                    let t = ((i + 1) * hop) as f64 / fs;
                    if t_n.is_none() && t >= t_end && norm(&d.text) == fin {
                        t_n = Some(t - t_end);
                    }
                    let kq = d.keying();
                    let open = kq.is_some_and(|(off, unit)| off >= gate * unit);
                    if !open {
                        continue;
                    }
                    let mut s = d.text.clone();
                    let end = d.heard_end_frame();
                    for e in d.peek()? {
                        if e.frame < end {
                            s += &e.ch;
                        }
                    }
                    if t < t_end {
                        sends += 1;
                        if !fin.replace(' ', "").starts_with(&s.replace(' ', "")) {
                            wrong += 1;
                            if show {
                                eprintln!("{snr} {wpm} -{:.2}: final {fin:?} peek {:?}", t_end - t, norm(&s));
                            }
                        }
                        continue;
                    }
                    let good = norm(&s) == fin;
                    if t_o.is_none() {
                        t_o = Some(t - t_end);
                        at_open = Some(good);
                        ratio.push(kq.unwrap().1 / (1.2 / wpm));
                        if !good && show {
                            eprintln!("{snr} {wpm} +{:.2}: final {fin:?} peek {:?}", t - t_end, norm(&s));
                        }
                    }
                    if t_p.is_none() && good {
                        t_p = Some(t - t_end);
                    }
                }
                let t_n = t_n.unwrap_or(tail);
                ln.push(t_n);
                lo.push(t_o.unwrap_or(tail));
                lp.push(t_p.unwrap_or(t_n).min(t_n));
                ok += (at_open == Some(true)) as usize;
                n += 1;
            }
            println!(
                "{snr:>4.0} {wpm:>4.0}  {:>9.2} {:>9.2} {:>9.2}  {ok:>6}/{n}  {:>10.2}",
                median(&mut ln.clone()),
                median(&mut lo.clone()),
                median(&mut lp.clone()),
                median(&mut ratio)
            );
            all_n.extend(ln);
            all_p.extend(lp);
            right += ok;
            tot += n;
        }
    }
    println!("while sending, gate open: peek not a prefix of the final copy {wrong} of {sends} frames");
    println!(
        "after: as is median {:.2} s, peek median {:.2} s; peek right when the gate first opens {right}/{tot}",
        median(&mut all_n),
        median(&mut all_p)
    );
    Ok(())
}
