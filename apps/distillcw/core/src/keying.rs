//! A station's keying as an operator hears it, from the channel filter's 5 ms blocks
//! (`Channel::fine`), and his unit learnt from what was copied of him. Used by the S&P demo
//! (`sp.rs`) and the C API (`dcw_rx_keying`).

/// A carrier within this of the channel's frequency is his, Hz.
pub(crate) const HIS_DF: f32 = 25.0;
/// ... and within this of his level, dB.
pub(crate) const HIS_DB: f32 = 6.0;

/// The runner's keying told from others' by what an operator hears: his pitch (the channel is
/// tuned to him: a carrier within `HIS_DF` Hz of it), his strength (within `HIS_DB` of his
/// level) and his element lengths (runs of a block or two are noise). Over the channel's last
/// 8 s at 5 ms: (his carrier off for, s; his unit, s), or None until 8 of his elements are heard.
/// `unit`: his unit as learned from his copied overs (`over_unit`, `UnitLearner`); without it,
/// from the carrier's dahs and dits (fooled by a fluttery signal, whose dahs break up).
pub fn carrier(ch: &crate::engine::Channel, unit: Option<f64>) -> Option<(f64, f64)> {
    let n = 8 * crate::FS as usize / crate::steer::FINE;
    let v: Vec<&(f64, f32, f32)> = ch.fine.iter().rev().take(n).collect::<Vec<_>>().into_iter().rev().collect();
    if v.len() < 200 {
        return None;
    }
    let mut p: Vec<f32> = v.iter().map(|x| x.1).collect();
    p.sort_by(f32::total_cmp);
    let floor = p[p.len() / 5];
    // his level: the upper half of what is on his pitch and well over the floor
    let mut mine: Vec<f32> = v.iter().filter(|x| x.1 > floor * 6.3 && x.2.abs() < HIS_DF).map(|x| x.1).collect();
    if mine.len() < 20 {
        return None;
    }
    mine.sort_by(f32::total_cmp);
    let global = mine[mine.len() * 3 / 4];
    // his level where he fades: the same over 1.5 s around each half second, the whole when
    // that holds too little
    let seg = crate::FS as usize / crate::steer::FINE / 2;
    let nseg = v.len().div_ceil(seg);
    let level: Vec<f32> = (0..nseg)
        .map(|k| {
            let (a, b) = ((k.saturating_sub(1)) * seg, ((k + 2) * seg).min(v.len()));
            let mut m: Vec<f32> = v[a..b].iter().filter(|x| x.1 > floor * 6.3 && x.2.abs() < HIS_DF).map(|x| x.1).collect();
            if m.len() < 15 {
                return global;
            }
            m.sort_by(f32::total_cmp);
            m[m.len() * 3 / 4]
        })
        .collect();
    let band = 10f32.powf(HIS_DB / 10.0);
    // runs of his carrier, a one-block hole in one closed
    let mut on: Vec<bool> = v
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let l = level[i / seg];
            x.2.abs() < HIS_DF && x.1 > (l / band).max(floor * 4.0) && x.1 < l * band
        })
        .collect();
    for i in 1..on.len().saturating_sub(1) {
        if !on[i] && on[i - 1] && on[i + 1] {
            on[i] = true;
        }
    }
    let mut runs: Vec<(usize, usize)> = vec![];
    let mut start = None;
    for (i, &o) in on.iter().enumerate() {
        match (o, start) {
            (true, None) => start = Some(i),
            (false, Some(s0)) => {
                runs.push((s0, i));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s0) = start {
        runs.push((s0, on.len()));
    }
    runs.retain(|r| r.1 - r.0 > 2);
    if runs.len() < 8 {
        return None;
    }
    let mut len: Vec<usize> = runs.iter().map(|r| r.1 - r.0).collect();
    len.sort_unstable();
    // a dah is 2 units longer than a dit however much of each the edges lose; the gap after
    // the last element is longer by what they lose, so it is taken off too
    let k = len.len().div_ceil(3);
    let blk = crate::steer::FINE as f64 / crate::FS as f64;
    let mean = |x: &[usize]| x.iter().sum::<usize>() as f64 / x.len() as f64;
    let (dit, dah) = (mean(&len[..k]), mean(&len[len.len() - k..]));
    let unit = match unit {
        Some(u) => u / blk,
        None if dah < 2.0 * dit => return None,
        None => (dah - dit) / 2.0,
    };
    let lost = (unit - dit).max(0.0);
    let last = runs.last().unwrap().1;
    let off = if last == on.len() { 0.0 } else { (v[v.len() - 1].0 - v[last - 1].0 - lost * blk).max(0.0) };
    let unit = unit * blk;
    Some((off, unit))
}


/// His unit (s) from one over copied: its text (words, single spaces) whose first character
/// was put out at `t0` and last at `t1`: its length in units from the first character's end to
/// the last's over the time between (each to the decoder's frame; CTC's spread of a word's
/// characters averages out over an over).
pub fn over_unit(text: &str, t0: f64, t1: f64) -> Option<f64> {
    let mut units = 0.0;
    let mut prev = ' ';
    for (i, c) in text.chars().enumerate() {
        if i > 0 && c != ' ' {
            units += if prev == ' ' { 7.0 } else { 3.0 } + crate::demo::char_units(c);
        }
        prev = c;
    }
    (units > 0.0).then(|| (t1 - t0) / units)
}

/// Overs further apart than this (s, between characters put out) are two.
pub const GAP_OVER_S: f64 = 1.2;

/// A channel's unit learnt from its copy, for a channel that may carry more than one station
/// (each over is one station's): the unit of the latest over once it is long enough (4
/// characters or more over 1 s or more), else the median of the earlier overs'.
#[derive(Default, Clone, Debug)]
pub struct UnitLearner {
    /// (time put out, character), last 20 s
    chars: std::collections::VecDeque<(f64, char)>,
    /// earlier overs' units (the last 8)
    done: std::collections::VecDeque<f64>,
    /// the over being learnt: its first character's time and its unit so far
    cur: Option<(f64, f64)>,
}

impl UnitLearner {
    /// A character put out at `t` (stream time); spaces are word gaps.
    pub fn push(&mut self, t: f64, c: char) {
        if c != ' ' {
            if let Some(&(tl, _)) = self.chars.iter().rev().find(|x| x.1 != ' ')
                && t - tl > GAP_OVER_S
            {
                // a new over: the last one's unit is kept
                if let Some((_, u)) = self.cur.take() {
                    self.done.push_back(u);
                    if self.done.len() > 8 {
                        self.done.pop_front();
                    }
                }
                self.chars.clear();
            }
        }
        self.chars.push_back((t, c));
        while self.chars.front().is_some_and(|x| x.0 < t - 20.0) {
            self.chars.pop_front();
        }
        let v: Vec<&(f64, char)> = self.chars.iter().collect();
        let (Some(first), Some(last)) = (v.iter().position(|x| x.1 != ' '), v.iter().rposition(|x| x.1 != ' ')) else { return };
        let text: String = v[first..=last].iter().map(|x| x.1).collect();
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let (t0, t1) = (v[first].0, v[last].0);
        if t1 - t0 >= 1.0 && text.chars().filter(|&c| c != ' ').count() >= 4 {
            if let Some(u) = over_unit(&text, t0, t1) {
                self.cur = Some((t0, u));
            }
        }
    }

    /// The unit, s, or None before an over long enough.
    pub fn unit(&self) -> Option<f64> {
        if let Some((_, u)) = self.cur {
            return Some(u);
        }
        let mut d: Vec<f64> = self.done.iter().copied().collect();
        d.sort_by(f64::total_cmp);
        d.get(d.len() / 2).copied()
    }
}
