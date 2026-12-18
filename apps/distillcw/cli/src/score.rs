//! Scoring the demo's copy against the truth: every word the decoder copied is put in one class,
//!
//! - right: a caller near that pitch (30 Hz) sent that very word then (word end within 1.2 s),
//!   or the start of the word it was cut off in when we began to send
//! - miscopy: a caller near that pitch was on the air, but sent no such word then
//!   (near: within 2 edits of one of its words; else garbage)
//! - neighbour: nobody within 30 Hz, but a caller 30-150 Hz away was on the air (its skirt or
//!   a channel pulled off it)
//! - nothing: nobody on the air within 150 Hz (noise copied as characters)
//!
//! and every call a caller sent is copied right or not, by its SNR.

use distillcw_core::demo::{edit_distance, is_call, Token};

/// A caller's transmission, kept when it ends.
pub struct Sent {
    pub who: String,
    pub f: f64,
    pub snr: f64,
    pub t0: f64,
    pub t1: f64,
    /// (word, end time)
    pub words: Vec<(String, f64)>,
    /// the word it was cut off in when we began to send (callers stop when they hear us)
    pub cut: Option<String>,
}

#[derive(Default, Clone, Copy)]
struct Count {
    right: usize,
    near: usize,
    garbage: usize,
    neighbour: usize,
    nothing: usize,
}

impl Count {
    fn n(&self) -> usize {
        self.right + self.near + self.garbage + self.neighbour + self.nothing
    }
    fn line(&self, name: &str) -> String {
        let n = self.n().max(1) as f64;
        let p = |x: usize| 100.0 * x as f64 / n;
        format!(
            "{name:<28} {:6}  right {:5.1}%  miscopy-near {:5.1}%  miscopy-garbage {:5.1}%  neighbour {:5.1}%  nothing {:5.1}%",
            self.n(),
            p(self.right),
            p(self.near),
            p(self.garbage),
            p(self.neighbour),
            p(self.nothing)
        )
    }
}

/// `sends`: our transmissions, (start, end).
pub fn report(copied: &[Token], truth: &[Sent], my: &str, sends: &[(f64, f64)]) {
    let on = |x: &Sent, t: f64| t >= x.t0 - 0.3 && t <= x.t1 + 1.2;
    let (mut all, mut calls, mut sure, mut crowd) = (Count::default(), Count::default(), Count::default(), [Count::default(); 3]);
    let mut wrong_sure = vec![];
    let mut cut_right = 0;
    for k in copied.iter().filter(|k| k.ch.is_some()) {
        let close: Vec<&Sent> = truth.iter().filter(|x| (x.f - k.f).abs() <= 30.0 && on(x, k.t_end)).collect();
        // the start of the word cut off; its last character may itself be cut short (D -.. cut
        // after the dah reads T), so only the characters before it must match
        let cut_ok = |x: &&Sent| {
            x.cut.as_ref().is_some_and(|c| {
                let head: String = k.text.chars().take(k.text.chars().count().saturating_sub(1)).collect();
                k.text.len() <= c.len() && c.starts_with(&head) && (x.t1 - k.t_end).abs() <= 1.2
            })
        };
        let class = if close.iter().any(|x| x.words.iter().any(|(w, e)| *w == k.text && (e - k.t_end).abs() <= 1.2)) {
            0
        } else if close.iter().any(cut_ok) {
            cut_right += 1;
            0
        } else if !close.is_empty() {
            if close.iter().any(|x| x.words.iter().any(|(w, _)| edit_distance(w, &k.text) <= 2)) { 1 } else { 2 }
        } else if truth.iter().any(|x| (x.f - k.f).abs() <= 150.0 && on(x, k.t_end)) {
            3
        } else {
            4
        };
        // how crowded: the nearest other caller on the air then
        let others: Vec<f64> = truth.iter().filter(|x| on(x, k.t_end)).map(|x| (x.f - k.f).abs()).collect();
        let gap = {
            let mut o = others.clone();
            o.sort_by(f64::total_cmp);
            // the station itself is the nearest when there is one within 30 Hz: take the next
            if o.first().is_some_and(|d| *d <= 30.0) { o.get(1).copied() } else { o.first().copied() }
        };
        let ci = match gap {
            Some(d) if d < 60.0 => 0,
            Some(d) if d < 150.0 => 1,
            _ => 2,
        };
        let bump = |c: &mut Count| match class {
            0 => c.right += 1,
            1 => c.near += 1,
            2 => c.garbage += 1,
            3 => c.neighbour += 1,
            _ => c.nothing += 1,
        };
        bump(&mut all);
        bump(&mut crowd[ci]);
        if is_call(&k.text, my) {
            bump(&mut calls);
            if k.conf >= 0.9 {
                bump(&mut sure);
                if class != 0 {
                    wrong_sure.push((k.t_end, k.f, k.text.clone(), class));
                }
            }
        }
    }
    println!("--- copy vs truth ({} caller transmissions)", truth.len());
    if std::env::var_os("DISTILLCW_LAG").is_some() {
        // copied end - true end, for exact words within 30 Hz and 8 s
        let mut d: Vec<f64> = vec![];
        for k in copied.iter().filter(|k| k.ch.is_some()) {
            let best = truth
                .iter()
                .filter(|x| (x.f - k.f).abs() <= 30.0)
                .flat_map(|x| x.words.iter().filter(|(w, _)| *w == k.text).map(|(_, e)| k.t_end - e))
                .filter(|v| v.abs() <= 8.0)
                .min_by(|a, b| a.abs().total_cmp(&b.abs()));
            d.extend(best);
        }
        d.sort_by(f64::total_cmp);
        let q = |p: f64| d[((d.len() - 1) as f64 * p) as usize];
        // copied start - true start, for a transmission's first word
        let mut st: Vec<f64> = vec![];
        for k in copied.iter().filter(|k| k.ch.is_some()) {
            let best = truth
                .iter()
                .filter(|x| (x.f - k.f).abs() <= 30.0 && x.words.first().is_some_and(|(w, _)| *w == k.text))
                .map(|x| k.start() - x.t0)
                .filter(|v| v.abs() <= 8.0)
                .min_by(|a, b| a.abs().total_cmp(&b.abs()));
            st.extend(best);
        }
        st.sort_by(f64::total_cmp);
        if !st.is_empty() {
            let q = |p: f64| st[((st.len() - 1) as f64 * p) as usize];
            println!("lag (copied start (est.) - true start) of {} first words: min {:.2} p10 {:.2} median {:.2} p90 {:.2} max {:.2}", st.len(), st[0], q(0.1), q(0.5), q(0.9), st[st.len() - 1]);
        }
        println!("lag (copied end - true end) of {} exact words: min {:.2} p10 {:.2} median {:.2} p90 {:.2} max {:.2}", d.len(), d[0], q(0.1), q(0.5), q(0.9), d[d.len() - 1]);
    }
    println!("{}", all.line("all words"));
    println!("  (of the right: {cut_right} the start of a call cut off when we began to send)");
    println!("{}", crowd[0].line("  another caller < 60 Hz"));
    println!("{}", crowd[1].line("  another caller 60-150 Hz"));
    println!("{}", crowd[2].line("  nobody within 150 Hz"));
    println!("{}", calls.line("calls"));
    println!("{}", sure.line("calls, every char >= 90%"));
    for (t, f, w, c) in wrong_sure.iter().take(25) {
        let cls = ["right", "near", "garbage", "neighbour", "nothing"][*c];
        // the most similar word sent within 30 Hz and 10 s, and how far off in time
        let sim = truth
            .iter()
            .filter(|x| (x.f - f).abs() <= 30.0)
            .flat_map(|x| x.words.iter().map(move |(v, e)| (edit_distance(v, w), e - t, v.clone(), x.f)))
            .filter(|c| c.1.abs() <= 10.0)
            .min_by(|a, b| a.0.cmp(&b.0).then(a.1.abs().total_cmp(&b.1.abs())));
        let sim = sim.map(|(d, dt, v, xf)| format!("closest {v} ({d} edits, ends {dt:+.1} s, {xf:.0} Hz)")).unwrap_or_default();
        println!("    sure but wrong: {:6.1} s {:5.0} Hz {:<10} {cls:<9} {sim}", t, f, w);
    }
    // recall: each call a caller sent, copied right?
    let mut bins = [(0usize, 0usize); 5];
    for x in truth {
        for (w, e) in x.words.iter().filter(|(w, _)| *w == x.who) {
            let b = match x.snr {
                s if s < -5.0 => 0,
                s if s < 0.0 => 1,
                s if s < 5.0 => 2,
                s if s < 10.0 => 3,
                _ => 4,
            };
            bins[b].0 += 1;
            if copied.iter().any(|k| k.text == *w && (k.f - x.f).abs() <= 30.0 && (k.t_end - e).abs() <= 1.2) {
                bins[b].1 += 1;
            }
        }
    }
    // why calls of 5 dB and up were missed
    let mut why: std::collections::BTreeMap<String, usize> = Default::default();
    let mut ex = vec![];
    for x in truth.iter().filter(|x| x.snr >= 5.0) {
        for (w, e) in x.words.iter().filter(|(w, _)| *w == x.who) {
            let got: Vec<&Token> = copied.iter().filter(|k| (k.f - x.f).abs() <= 30.0 && (k.t_end - e).abs() <= 1.5).collect();
            if got.iter().any(|k| k.text == *w) {
                continue;
            }
            let crowd = truth.iter().any(|y| !std::ptr::eq(x, y) && (y.f - x.f).abs() < 60.0 && y.t0 < *e && y.t1 > e - 2.0);
            let kind = if got.is_empty() {
                "nothing copied"
            } else if got.iter().any(|k| w.ends_with(&k.text) || w.contains(&k.text)) {
                "part of it (start or end missing)"
            } else if got.iter().any(|k| edit_distance(&k.text, w) <= 2) {
                "1-2 characters wrong"
            } else {
                "other text"
            };
            let key = format!("{kind}{}", if crowd { ", another caller < 60 Hz" } else { ", alone" });
            *why.entry(key).or_default() += 1;
            if ex.len() < 12 {
                let g: Vec<String> = got.iter().map(|k| format!("{}@{:.0}", k.text, k.f)).collect();
                ex.push(format!("    {:6.1} s {:5.0} Hz {:+3.0} dB {:<10} copied [{}]{}", e, x.f, x.snr, w, g.join(" "), if crowd { " crowded" } else { "" }));
            }
        }
    }
    println!("calls >= 5 dB missed, why:");
    for (k, n) in &why {
        println!("    {n:4}  {k}");
    }
    for l in &ex {
        println!("{l}");
    }
    // calls of 0 dB and up, by when the transmission began after our last one ended (a muted
    // receiver comes back just before), and how the missed ones were missed
    let mut by_gap = [(0usize, 0usize); 3];
    let (mut first_wrong, mut other_wrong, mut not_copied) = (0, 0, 0);
    for x in truth.iter().filter(|x| x.snr >= 0.0) {
        let Some(end) = sends.iter().map(|s| s.1).filter(|&e| e <= x.t0).reduce(f64::max) else { continue };
        let b = match x.t0 - end {
            g if g < 0.6 => 0,
            g if g < 1.5 => 1,
            _ => 2,
        };
        for (w, e) in x.words.iter().filter(|(w, _)| *w == x.who).take(1) {
            by_gap[b].0 += 1;
            let got: Vec<&Token> = copied.iter().filter(|k| (k.f - x.f).abs() <= 30.0 && (k.t_end - e).abs() <= 1.5).collect();
            if got.iter().any(|k| k.text == *w) {
                by_gap[b].1 += 1;
            } else if let Some(k) = got.iter().min_by_key(|k| edit_distance(&k.text, w)).filter(|k| edit_distance(&k.text, w) <= 2) {
                // the first character wrong or missing, the rest right
                let rest: String = w.chars().skip(1).collect();
                if k.text.ends_with(&rest) { first_wrong += 1 } else { other_wrong += 1 }
            } else {
                not_copied += 1;
            }
        }
    }
    println!(
        "calls >= 0 dB (their first), copied right, by start after our send: < 0.6 s {}/{}  0.6-1.5 s {}/{}  >= 1.5 s {}/{}; missed: first character wrong or missing {first_wrong}, other 1-2 characters {other_wrong}, not copied {not_copied}",
        by_gap[0].1, by_gap[0].0, by_gap[1].1, by_gap[1].0, by_gap[2].1, by_gap[2].0
    );
    let names = ["< -5 dB", "-5..0 dB", "0..5 dB", "5..10 dB", ">= 10 dB"];
    print!("calls sent, copied right:");
    for (n, (a, b)) in names.iter().zip(bins) {
        print!("  {n} {b}/{a}");
    }
    println!();
}
