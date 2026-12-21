//! Spots from the copied text: which station is on which frequency.
//!
//! Each channel's text only grows (`engine::Line`s are appended to), so the spotter keeps how far
//! it has read every channel and takes the words added since. A callsign is spotted once it has
//! been copied the same twice on the channel within [`TWICE_S`]: a bust seldom comes out the
//! same twice, and a runner repeats his CQ within seconds (one copy with `CQ` around it gave
//! four spots of busts of one weak station in a minute of synthetic band). The spot says `CQ`
//! when a copy had `CQ` or `TEST` up to [`CONTEXT_WORDS`] words before it or right after it
//! (`JA1ABC TEST`). A word run into the call (`JA1ABCCQ`, `TUJA1ABC`: a short gap read as none)
//! is split off first. A station is then not spotted again within [`MERGE_HZ`] for
//! [`RESPOT_S`], as RBN does.

use std::collections::{HashMap, VecDeque};

use distillcw_core::engine::Line;

/// Words before a callsign searched for its context.
pub const CONTEXT_WORDS: usize = 3;
/// A callsign is spotted when copied twice within this long, s.
pub const TWICE_S: f64 = 120.0;
/// The same callsign this close in frequency is the same spot, Hz ...
pub const MERGE_HZ: f64 = 500.0;
/// ... and is not spotted again for this long, s.
pub const RESPOT_S: f64 = 600.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// calling CQ (`CQ`, `TEST` around the call)
    Cq,
    /// sending its call
    Heard,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Spot {
    /// stream time of the channel's line the call was in, s
    pub t: f64,
    pub hz: f64,
    pub call: String,
    pub snr_db: Option<f64>,
    pub kind: Kind,
}

/// Whether `w` can be a callsign: `PREFIX DIGIT SUFFIX`, the prefix 1-3 characters with a
/// letter in it, the suffix 1-4 letters (`JH6OAY`, `7K1XYZ`, `8J1A`, `3D2AG`), with at most one
/// `/` part (`JL3VUL/3`, `DL/JA1ABC`, `/P`, `/QRP`). Not the exchange (`5NN`, `599`, `10H`, `R5NN`),
/// nor an exchange run into the report (`21P5NN`: no prefix begins with two digits).
pub fn is_call(w: &str) -> bool {
    let parts: Vec<&str> = w.split('/').collect();
    if parts.len() > 2 || parts.iter().any(|p| p.is_empty() || !p.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())) {
        return false;
    }
    // the longer part is the call itself (the other a prefix or suffix)
    let base = *parts.iter().max_by_key(|p| p.len()).unwrap();
    let b = base.as_bytes();
    if !(3..=8).contains(&b.len()) {
        return false;
    }
    // the last digit splits prefix and suffix
    let Some(d) = b.iter().rposition(|c| c.is_ascii_digit()) else { return false };
    let (prefix, suffix) = (&b[..d], &b[d + 1..]);
    if prefix.is_empty() || prefix.len() > 3 || !prefix.iter().any(|c| c.is_ascii_uppercase()) {
        return false;
    }
    // no prefix begins with two digits: an exchange run into a report (`21P5NN`, `10M5NN`)
    if prefix.len() >= 2 && prefix[0].is_ascii_digit() && prefix[1].is_ascii_digit() {
        return false;
    }
    if suffix.is_empty() || suffix.len() > 4 || !suffix.iter().all(|c| c.is_ascii_uppercase()) {
        return false;
    }
    // a signal report run into a letter: R5NN, E5NN
    !(suffix == b"NN" && b[d] == b'5' && prefix.len() == 1)
}

fn is_cq(w: &str) -> bool {
    matches!(w, "CQ" | "TEST")
}

/// A word with `CQ`, `TEST`, `TU` or `DE` run into a callsign split into both (`JA1ABCCQ` →
/// `JA1ABC CQ`); any other word as it is.
fn split_run_on(w: String) -> Vec<String> {
    if is_call(&w) && !w.ends_with("CQ") {
        return vec![w];
    }
    for a in ["CQ", "TEST"] {
        if let Some(c) = w.strip_suffix(a)
            && is_call(c)
        {
            return vec![c.to_string(), a.to_string()];
        }
    }
    for a in ["CQ", "TEST", "TU", "DE"] {
        if let Some(c) = w.strip_prefix(a)
            && is_call(c)
        {
            return vec![a.to_string(), c.to_string()];
        }
    }
    vec![w]
}

/// What has been read of one channel.
struct Chan {
    /// line index and byte offset read up to
    line: usize,
    pos: usize,
    /// the word being copied (no space after it yet)
    partial: String,
    /// the last words, for context
    words: VecDeque<String>,
    /// a call copied: when, and whether with `CQ` / `TEST` around it
    heard: HashMap<String, VecDeque<(f64, bool)>>,
    /// still open (cleared before each pass, set by `feed`)
    live: bool,
}

#[derive(Default)]
pub struct Spotter {
    chans: HashMap<(usize, u64), Chan>,
    /// spots given: call → (Hz, stream time)
    given: HashMap<String, Vec<(f64, f64)>>,
}

impl Spotter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Start of a pass over the open channels.
    pub fn begin(&mut self) {
        for c in self.chans.values_mut() {
            c.live = false;
        }
    }

    /// End of a pass: forget channels that were not fed (closed).
    pub fn end(&mut self) {
        self.chans.retain(|_, c| c.live);
    }

    /// The channel `key` (sub-band, channel id) at `hz` with these lines: the spots in what was
    /// added since its last call. `snr_db` is given with every spot from it.
    pub fn feed(&mut self, key: (usize, u64), hz: f64, snr_db: Option<f64>, lines: &[Line]) -> Vec<Spot> {
        let c = self.chans.entry(key).or_insert_with(|| Chan { line: 0, pos: 0, partial: String::new(), words: VecDeque::new(), heard: HashMap::new(), live: true });
        c.live = true;
        let mut new: Vec<(String, f64)> = vec![];
        while c.line < lines.len() {
            let l = &lines[c.line];
            for ch in l.text[c.pos.min(l.text.len())..].chars() {
                if ch.is_whitespace() {
                    if !c.partial.is_empty() {
                        new.push((std::mem::take(&mut c.partial), l.t));
                    }
                } else {
                    c.partial.push(ch);
                }
            }
            c.pos = l.text.len();
            if c.line + 1 < lines.len() {
                // a new line began: the last word of this one is whole
                if !c.partial.is_empty() {
                    new.push((std::mem::take(&mut c.partial), l.t));
                }
                c.line += 1;
                c.pos = 0;
            } else {
                break;
            }
        }
        let new: Vec<(String, f64)> = new.into_iter().flat_map(|(w, t)| split_run_on(w).into_iter().map(move |x| (x, t))).collect();
        let mut found: Vec<(String, Kind, f64)> = vec![];
        let mut copied = |c: &mut Chan, call: &str, cq: bool, t: f64| {
            let h = c.heard.entry(call.to_string()).or_default();
            while h.front().is_some_and(|&(t0, _)| t - t0 > TWICE_S) {
                h.pop_front();
            }
            h.push_back((t, cq));
            if h.len() >= 2 {
                found.push((call.to_string(), if h.iter().any(|x| x.1) { Kind::Cq } else { Kind::Heard }, t));
            }
        };
        for (w, t) in new {
            // `CALL TEST`: the call before this word was a CQ's
            if is_cq(&w)
                && let Some(prev) = c.words.back()
                && is_call(prev)
                && let Some(last) = c.heard.get_mut(prev.as_str()).and_then(|h| h.back_mut())
            {
                last.1 = true;
            }
            if is_call(&w) {
                let cq = c.words.iter().rev().take(CONTEXT_WORDS).any(|x| is_cq(x));
                copied(c, &w, cq, t);
            }
            c.words.push_back(w);
            if c.words.len() > CONTEXT_WORDS + 1 {
                c.words.pop_front();
            }
        }
        c.heard.retain(|_, h| !h.is_empty());
        let mut out = vec![];
        for (call, kind, t) in found {
            let g = self.given.entry(call.clone()).or_default();
            g.retain(|&(_, t0)| t - t0 < RESPOT_S);
            if g.iter().any(|&(f, _)| (f - hz).abs() <= MERGE_HZ) {
                continue;
            }
            g.push((hz, t));
            out.push(Spot { t, hz, call, snr_db, kind });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(t: f64, s: &str) -> Line {
        Line { t, text: s.to_string(), conf: vec![] }
    }

    #[test]
    fn callsigns_and_not() {
        for c in ["JH6OAY", "JA1ABC", "7K1XYZ", "8J1A", "3D2AG", "JL3VUL/3", "DL/JA1ABC", "K1ABC/QRP", "N8PW", "G3TE", "JA1ABC/P"] {
            assert!(is_call(c), "{c}");
        }
        for w in ["5NN", "599", "10H", "13M", "R5NN", "E5NN", "TEST", "CQ", "JA1", "TU", "73", "1234", "JA1ABCDE", "A/B/C", "JA1AB?", "21P5NN", "10M5NN", "107M5NN"] {
            assert!(!is_call(w), "{w}");
        }
    }

    #[test]
    fn cq_spots_on_the_second_copy_and_once() {
        let mut s = Spotter::new();
        let mut l = vec![line(1.0, "CQ TEST JH6OAY JH6O")];
        assert!(s.feed((0, 1), 7012_300.0, Some(20.0), &l).is_empty());
        // the half-copied word is held until it is whole
        l[0].text += "AY CQ TEST JH6OAY ";
        let a = s.feed((0, 1), 7012_300.0, Some(20.0), &l);
        assert_eq!(a.len(), 1);
        assert_eq!((a[0].call.as_str(), a[0].kind), ("JH6OAY", Kind::Cq));
        // the same call is not spotted again
        l[0].text += "CQ TEST JH6OAY ";
        assert!(s.feed((0, 1), 7012_300.0, Some(20.0), &l).is_empty());
    }

    #[test]
    fn call_then_test_is_cq() {
        let mut s = Spotter::new();
        let a = s.feed((3, 9), 7020_000.0, None, &[line(0.0, "TU JL3VUL/3 TEST JL3VUL/3 ")]);
        assert_eq!(a.len(), 1);
        assert_eq!((a[0].call.as_str(), a[0].kind), ("JL3VUL/3", Kind::Cq));
    }

    #[test]
    fn words_run_into_the_call_are_split() {
        let mut s = Spotter::new();
        let a = s.feed((0, 1), 7025_200.0, None, &[line(0.0, "CQ TEST JH2OX JH2OXCQ TEST JH2OX ")]);
        assert_eq!(a.iter().map(|x| (x.call.as_str(), x.kind)).collect::<Vec<_>>(), [("JH2OX", Kind::Cq)]);
        assert_eq!(split_run_on("TUJA1ABC".into()), ["TU", "JA1ABC"]);
        assert_eq!(split_run_on("JA1ABC".into()), ["JA1ABC"]);
    }

    #[test]
    fn busts_are_not_spotted() {
        let mut s = Spotter::new();
        let a = s.feed((0, 1), 7055_500.0, None, &[line(0.0, "CQ CQ DE UA5ZO UA5ZMT K CQ CQ DE UA5ZM KA5Z K ")]);
        assert!(a.is_empty(), "{a:?}");
    }

    #[test]
    fn a_call_without_context_needs_two_copies() {
        let mut s = Spotter::new();
        assert!(s.feed((0, 1), 7001_000.0, None, &[line(0.0, "JA1ABC 1")]).is_empty());
        // a bust once, the call again in a new line
        let l = [line(0.0, "JA1ABC 1"), line(5.0, "0M JA1AXC JA1ABC ")];
        let a = s.feed((0, 1), 7001_000.0, None, &l);
        assert_eq!(a.iter().map(|x| x.call.as_str()).collect::<Vec<_>>(), ["JA1ABC"]);
        assert_eq!(a[0].kind, Kind::Heard);
    }

    #[test]
    fn respot_only_after_a_while_or_elsewhere() {
        let mut s = Spotter::new();
        let cq = "CQ JA1ABC CQ JA1ABC ";
        assert_eq!(s.feed((0, 1), 7010_000.0, None, &[line(0.0, cq)]).len(), 1);
        // another channel, 200 Hz off (a neighbouring sub-band): the same spot
        assert!(s.feed((1, 2), 7010_200.0, None, &[line(10.0, cq)]).is_empty());
        // 5 kHz up: a new spot (QSY)
        assert_eq!(s.feed((5, 3), 7015_000.0, None, &[line(20.0, cq)]).len(), 1);
        // back after the respot time
        assert_eq!(s.feed((0, 4), 7010_000.0, None, &[line(700.0, cq)]).len(), 1);
    }

    #[test]
    fn closed_channels_are_forgotten() {
        let mut s = Spotter::new();
        s.begin();
        s.feed((0, 1), 7010_000.0, None, &[line(0.0, "JA1ABC ")]);
        s.end();
        assert_eq!(s.chans.len(), 1);
        s.begin();
        s.end();
        // channel 1 closed: forgotten, with the copy it had
        assert!(s.chans.is_empty());
    }
}
