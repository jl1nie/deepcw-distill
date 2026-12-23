//! A contest run for the demo: the ARRL International DX Contest (CW) worked from Japan.
//!
//! We call `CQ TEST <MY>`; only W/VE stations call (rules: DX works W/VE only), each sends its
//! call, we send `<CALL> 5NN <POWER>`, it answers with its report and its state or province
//! (`TU 5NN MA`), we close with `TU`. A QSO counts only when the call and the state are both
//! logged right (a wrong exchange loses the QSO in log checking).
//!
//! The callers as the data show them (RBN, 2026-02-21/22, the contest weekend: 9,504 North
//! American stations as five JA skimmers heard them, one per skimmer, station, band and hour):
//! - speed: median 29 wpm, 10-90% 25-33 wpm (`SPEED`);
//! - signal: SNR in 500 Hz median 16 dB, 10-90% 5-31 dB (`SNR500`). Those are stations calling
//!   CQ (runners, mostly big stations) as skimmers hear them (nothing much under 3 dB), so the
//!   callers of a JA station are put `snr_shift` dB lower (an assumption; sweep it) and the
//!   weak tail is extended under the skimmers' limit.
//!
//! What the data do not give, and is assumed here (each a field of `Contest`, so it can be
//! swept): auroral flutter on the polar path to the east coast and another JA station running
//! near us now and then. The band's noise steps and QRN are every demo's (`demo::Band`).

use crate::demo::Rng;

/// The multipliers W/VE stations send, as the ARRL DX rules (v2.0, 2024-01-04, 5.2.3) count
/// them: the 48 contiguous states (Alaska and Hawaii count as DXCC entities), the District of
/// Columbia (DC), and the Canadian provinces and territories plus Labrador (LB: VO2 counts apart
/// from VO1, NL, "by reason of tradition"). Abbreviations as the ARRL Contest Multipliers List;
/// Canada: NB (VE1, VE9), NS (VE1), QC (VE2), ON (VE3), MB (VE4), SK (VE5), AB (VE6), BC (VE7),
/// NT (VE8), NL (VO1), LB (VO2), NU (VY0), YT (VY1), PE (VY2). The US ones (with DC) come first.
pub const STATES: &[&str] = &[
    "CT", "ME", "MA", "NH", "RI", "VT", "NY", "NJ", "PA", "DE", "MD", "DC", "AL", "FL", "GA", "KY", "NC", "SC", "TN", "VA",
    "AR", "LA", "MS", "NM", "OK", "TX", "CA", "AZ", "ID", "MT", "NV", "OR", "UT", "WA", "WY", "MI", "OH", "WV", "IL", "IN",
    "WI", "CO", "IA", "KS", "MN", "MO", "NE", "ND", "SD", "NB", "NS", "QC", "ON", "MB", "SK", "AB", "BC", "NT", "NL", "LB",
    "NU", "YT", "PE",
];

/// How many of `STATES` are US (the 48 states and DC).
const US_N: usize = 49;

/// The states of each US call area (index = the digit).
const AREAS: [&[&str]; 10] = [
    &["CO", "IA", "KS", "MN", "MO", "NE", "ND", "SD"],
    &["CT", "ME", "MA", "NH", "RI", "VT"],
    &["NY", "NJ"],
    &["PA", "DE", "MD", "DC"],
    &["AL", "FL", "GA", "KY", "NC", "SC", "TN", "VA"],
    &["AR", "LA", "MS", "NM", "OK", "TX"],
    &["CA"],
    &["AZ", "ID", "MT", "NV", "OR", "UT", "WA", "WY"],
    &["MI", "OH", "WV"],
    &["IL", "IN", "WI"],
];

/// RBN SNR (dB in 500 Hz) of NA stations heard in JA: bins (from, to, share %); the first bin
/// extends the tail under the skimmers' limit (assumed).
const SNR500: &[(f64, f64, f64)] = &[
    (-6.0, 0.0, 5.0),
    (0.0, 3.0, 2.4),
    (3.0, 6.0, 7.8),
    (6.0, 10.0, 15.3),
    (10.0, 15.0, 18.3),
    (15.0, 20.0, 17.0),
    (20.0, 25.0, 15.1),
    (25.0, 30.0, 11.2),
    (30.0, 40.0, 10.3),
    (40.0, 50.0, 2.5),
];

/// RBN speed (wpm) of the same stations: bins (from, to, share %).
const SPEED: &[(f64, f64, f64)] = &[(18.0, 20.0, 0.3), (20.0, 24.0, 5.0), (24.0, 28.0, 22.9), (28.0, 32.0, 48.1), (32.0, 36.0, 20.2), (36.0, 40.0, 3.3), (40.0, 45.0, 0.2)];

fn from_bins(r: &mut Rng, bins: &[(f64, f64, f64)]) -> f64 {
    let total: f64 = bins.iter().map(|b| b.2).sum();
    let mut u = r.random() * total;
    for &(a, b, w) in bins {
        if u < w {
            return r.uniform(a, b);
        }
        u -= w;
    }
    let last = bins[bins.len() - 1];
    r.uniform(last.0, last.1)
}

/// What JA stations send for their power, by the powers their licences allow: (share %, the
/// forms with their shares). The shares are guesses, not from logs. No form is a state's
/// abbreviation (`STATES`): 20 W as UT and 90 W as NT are left out.
const JA_POWER: &[(f64, &[(&str, f64)])] = &[
    (40.0, &[("ATT", 60.0), ("1TT", 25.0), ("100", 15.0)]),
    (25.0, &[("KW", 50.0), ("1KW", 25.0), ("ATTT", 15.0), ("K", 10.0)]),
    (15.0, &[("5TT", 50.0), ("ETT", 25.0), ("500", 25.0)]),
    (10.0, &[("2TT", 50.0), ("200", 30.0), ("UTT", 20.0)]),
    (7.0, &[("5T", 50.0), ("ET", 25.0), ("50", 25.0)]),
    (3.0, &[("1T", 40.0), ("AT", 30.0), ("10", 30.0)]),
];

/// A JA station's exchange, "5NN KW" and the like (599 one time in ten): always the same for a
/// call, and drawn from the call alone, so no other draw of the simulation moves.
pub fn ja_exchange(call: &str) -> String {
    fn draw<T: Copy>(r: &mut Rng, v: impl Iterator<Item = (T, f64)> + Clone) -> T {
        let mut u = r.random() * v.clone().map(|x| x.1).sum::<f64>();
        let mut last = None;
        for (x, w) in v {
            last = Some(x);
            if u < w {
                break;
            }
            u -= w;
        }
        last.expect("something to draw")
    }
    // FNV-1a
    let mut r = Rng::new(call.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3)));
    let forms = draw(&mut r, JA_POWER.iter().map(|x| (x.1, x.0)));
    let power = draw(&mut r, forms.iter().copied());
    format!("{} {power}", if r.random() < 0.1 { "599" } else { "5NN" })
}

/// The scenario's settings.
#[derive(Debug, Clone)]
pub struct Contest {
    /// callers this much under the RBN runners, dB
    pub snr_shift: f64,
    /// share of east-coast callers (W1-4, W8, VE1-3, VE9, VO) with auroral flutter
    pub flutter: f64,
    /// share of the time each of the other JA run stations near us is on (`qrm_n` of them)
    pub qrm: f64,
    /// how many other JA run stations there are near us, each on and off by itself
    pub qrm_n: usize,
    /// how far from us each sets up, Hz (either side; 60 Hz or more from another)
    pub qrm_hz: (f64, f64),
    /// chance that a W/VE station answers one of their CQs (heard here: his call, his report)
    pub qrm_callers: f64,
    /// share of the stations we work that call us again later, 1-10 minutes on (a dupe: worked
    /// as any QSO and not counted; an assumption, not a measurement)
    pub dupe: f64,
    /// what we send for our power (100 W in cut numbers)
    pub power: String,
}

impl Default for Contest {
    fn default() -> Self {
        // three run stations within 80-400 Hz, each on half the time, answered as ours are: on
        // a contest's 40 m a free 500 Hz is rare (user's reviewer, 2026-12-22). Until then one
        // station, 120-230 Hz off, on 15% of the time, its callers unheard: qrm=0.15, qrm_n=1,
        // qrm_lo=120, qrm_hi=230, qrm_callers=0
        Self { snr_shift: 6.0, flutter: 0.2, qrm: 0.5, qrm_n: 3, qrm_hz: (80.0, 400.0), qrm_callers: 0.7, dupe: 0.01, power: "ATT".into() }
    }
}

impl Contest {
    /// `DISTILLCW_CONTEST="key=value,..."` (snr_shift, flutter, qrm, qrm_n, qrm_lo, qrm_hi,
    /// qrm_callers, dupe, power) on top
    /// of the defaults.
    pub fn from_env() -> Self {
        let mut c = Self::default();
        if let Ok(v) = std::env::var("DISTILLCW_CONTEST") {
            for kv in v.split(',').filter(|s| !s.is_empty()) {
                let Some((k, v)) = kv.split_once('=') else { continue };
                let f = v.trim().parse::<f64>().ok();
                match k.trim() {
                    "snr_shift" => c.snr_shift = f.unwrap_or(c.snr_shift),
                    "flutter" => c.flutter = f.unwrap_or(c.flutter),
                    "qrm" => c.qrm = f.unwrap_or(c.qrm),
                    "qrm_n" => c.qrm_n = f.map_or(c.qrm_n, |x| x as usize),
                    "qrm_lo" => c.qrm_hz.0 = f.unwrap_or(c.qrm_hz.0),
                    "qrm_hi" => c.qrm_hz.1 = f.unwrap_or(c.qrm_hz.1),
                    "qrm_callers" => c.qrm_callers = f.unwrap_or(c.qrm_callers),
                    "dupe" => c.dupe = f.unwrap_or(c.dupe),
                    "power" => c.power = v.trim().to_string(),
                    _ => {}
                }
            }
        }
        c
    }

    /// A caller's SNR in 2500 Hz (the demo's unit).
    pub fn snr(&self, r: &mut Rng) -> f64 {
        from_bins(r, SNR500) - 7.0 - self.snr_shift
    }

    pub fn wpm(&self, r: &mut Rng) -> f64 {
        from_bins(r, SPEED)
    }
}

/// Individual calls issued to JA stations: call area, licences by area (roughly as the
/// population), prefixes used up (of `JA_PREFIXES`, in the order of issue), and the newest call's
/// suffix with the next prefix (the bureaus' newest calls on 2026-11-02, hamlife.jp:
/// JO4PAK, JJ5TPS, JQ7GFW, JM8WLH, JF9TQP, JK0ATT; areas 1, 2, 3 and 6 have been through all of
/// theirs and issue old ones again: JQ6 was the last there, JS6 is Okinawa's, up to JS6VAL).
const JA_AREAS: [(u8, f64, usize, &str); 10] = [
    (0, 5.0, 8, "ATT"),
    (1, 30.0, 16, ""),
    (2, 12.0, 16, ""),
    (3, 15.0, 16, ""),
    (4, 6.0, 12, "PAK"),
    (5, 3.0, 7, "TPS"),
    (6, 9.0, 15, "VAL"),
    (7, 7.0, 14, "GFW"),
    (8, 5.0, 11, "WLH"),
    (9, 3.0, 4, "TQP"),
];
const JA_PREFIXES: [&str; 16] = ["JA", "JH", "JR", "JE", "JF", "JG", "JI", "JJ", "JK", "JL", "JM", "JN", "JO", "JP", "JQ", "JS"];
/// Shares assumed: two-letter suffixes among the JA prefix's stations (1952-54, still active), of
/// 7K-7N in area 1 (issued 1990-2003), of club stations (Y.., Z..).
const JA_TWO: f64 = 0.3;
const JA_7K: f64 = 0.15;
const JA_CLUB: f64 = 0.04;

/// A JA call as issued, and its call area. Two-letter suffixes only with JA (area 1, 2: AA-VZ,
/// 9: AA-DS, 0: AA-EF); 7K-7N only with 1-4, all of them area 1; no suffix that reads as a Q code
/// or a distress call.
pub fn ja_call(r: &mut Rng) -> (String, u8) {
    let letter = |r: &mut Rng, n: usize| (b'A' + r.below(n) as u8) as char;
    let mut u = r.random() * JA_AREAS.iter().map(|x| x.1).sum::<f64>();
    let &(area, _, full, newest) = JA_AREAS
        .iter()
        .find(|x| {
            u -= x.1;
            u < 0.0
        })
        .unwrap_or(&JA_AREAS[1]);
    if r.random() < JA_CLUB {
        return (format!("JA{area}{}{}{}", if r.random() < 0.5 { 'Y' } else { 'Z' }, letter(r, 26), letter(r, 26)), area);
    }
    let digit = |d: u8| (b'0' + d) as char;
    let (pre, d, newest) = if area == 1 && r.random() < JA_7K {
        (["7K", "7L", "7M", "7N"][r.below(4)], digit(1 + r.below(4) as u8), "")
    } else {
        // the prefix under way, as much of it as has been issued
        let part = newest.bytes().next().map_or(0.0, |c| (c - b'A') as f64 / 24.0);
        let i = ((r.random() * (full as f64 + part)) as usize).min(JA_PREFIXES.len() - 1);
        (JA_PREFIXES[i], digit(area), if i == full { newest } else { "" })
    };
    if pre == "JA" && r.random() < JA_TWO {
        let last = match area {
            1 | 2 => "VZ",
            9 => "DS",
            0 => "EF",
            _ => "ZZ",
        };
        loop {
            let s: String = (0..2).map(|_| letter(r, 26)).collect();
            if s.as_str() <= last {
                return (format!("{pre}{d}{s}"), area);
            }
        }
    }
    loop {
        // A-X: individuals (Y, Z: clubs)
        let s: String = [letter(r, 24), letter(r, 26), letter(r, 26)].iter().collect();
        let never = (s.as_str() >= "QRA" && s.as_str() <= "QTZ") || ["SOS", "OSO", "TTT", "XXX", "DDD"].contains(&s.as_str());
        if !never && (newest.is_empty() || s.as_str() <= newest) {
            return (format!("{pre}{d}{s}"), area);
        }
    }
}

/// A W/VE call (48 states and Canada): K, W, N, AA-AL, VE, VA, VO, VY; not KH6, KL7, KP4 and
/// the like, nor portables. One digit, then one to three letters: `N99FC` or `KB1FVDG` is a
/// miscopy.
pub fn is_wve(call: &str) -> bool {
    let suffix = call.find(|c: char| c.is_ascii_digit()).map_or("", |i| &call[i + 1..]);
    wve_prefix(call) && (1..=3).contains(&suffix.len()) && suffix.chars().all(|c| c.is_ascii_uppercase())
}

/// It begins as a W/VE call does, whatever follows: such a call, or a miscopy of one, never a
/// station that is no contact for us.
pub fn wve_prefix(call: &str) -> bool {
    if call.contains('/') {
        return false;
    }
    let c: Vec<char> = call.chars().collect();
    let Some(d) = c.iter().position(|x| x.is_ascii_digit()) else { return false };
    let pre: String = c[..d].iter().collect();
    let us = match pre.as_str() {
        "K" | "W" | "N" => true,
        p if p.len() == 2 && (p.starts_with('K') || p.starts_with('W') || p.starts_with('N')) => !matches!(&p[1..], "H" | "L" | "P"),
        p if p.len() == 2 && p.starts_with('A') => ('A'..='K').contains(&p.chars().nth(1).unwrap_or(' ')) && !matches!(&p[1..], "H" | "L" | "P"),
        _ => false,
    };
    us || matches!(pre.as_str(), "VE" | "VA" | "VO" | "VY")
}

/// A made-up W/VE call.
pub fn wve_call(r: &mut Rng) -> String {
    const PRE: &[&str] = &["K", "W", "N", "K", "W", "N", "AA", "AB", "AC", "AD", "AE", "AF", "AG", "AI", "AJ", "AK", "KA", "KB", "KC", "KD", "KE", "KF", "KG", "KI", "KJ", "KK", "KN", "KO", "KQ", "KR", "KS", "KT", "KU", "KV", "KW", "KX", "KY", "KZ", "NA", "NB", "NC", "ND", "NE", "NF", "NG", "NI", "NJ", "NK", "NM", "NN", "NO", "NQ", "NR", "NS", "NT", "NU", "NV", "NW", "NX", "NY", "NZ", "WA", "WB", "WD", "WG", "WJ", "WK", "WO", "WQ", "WR", "WS", "WT", "WU", "WV", "WW", "WX", "WY", "WZ", "VE", "VE", "VA", "VO", "VY"];
    let pre = PRE[r.below(PRE.len())];
    let digit = match pre {
        "VO" => 1 + r.below(2),
        "VY" => r.below(3),
        p if p.starts_with('V') => [1, 2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 9][r.below(12)],
        _ => r.below(10),
    };
    let n = if pre.len() == 1 { 2 + r.below(2) } else { 1 + r.below(3) };
    let suffix: String = (0..n).map(|_| (b'A' + r.below(26) as u8) as char).collect();
    format!("{pre}{digit}{suffix}")
}

/// The state or province a W/VE station sends: its call area's (a tenth of them live
/// elsewhere).
pub fn state_of(r: &mut Rng, call: &str) -> String {
    let moved = r.random() < 0.1;
    let digit = call.chars().find(|c| c.is_ascii_digit()).and_then(|c| c.to_digit(10)).unwrap_or(0) as usize;
    let ve = call.starts_with("VE") || call.starts_with("VA") || call.starts_with("VO") || call.starts_with("VY");
    if moved {
        let n = if ve { STATES.len() } else { US_N };
        return STATES[r.below(n)].into();
    }
    if ve {
        let s = match (&call[..2], digit) {
            ("VO", 2) => "LB",
            ("VO", _) => "NL",
            (_, 1) if r.random() < 0.3 => "NB",
            ("VY", 1) => "YT",
            ("VY", 2) => "PE",
            ("VY", 0) => "NU",
            (_, 1) => "NS",
            (_, 2) => "QC",
            (_, 3) => "ON",
            (_, 4) => "MB",
            (_, 5) => "SK",
            (_, 6) => "AB",
            (_, 7) => "BC",
            (_, 8) => "NT",
            (_, 9) => "NB",
            _ => "ON",
        };
        return s.into();
    }
    let a = AREAS[digit];
    a[r.below(a.len())].into()
}

/// Whether `state` is one of the call's area (US: the digit's states; Canada: the prefix's
/// province). A station may live elsewhere (a tenth do here), so a state that does not fit is
/// not wrong, only not confirmed by the call.
pub fn fits_call(call: &str, state: &str) -> bool {
    let Some(digit) = call.chars().find(|c| c.is_ascii_digit()).and_then(|c| c.to_digit(10)) else { return false };
    let ve = ["VE", "VA", "VO", "VY"].iter().any(|p| call.starts_with(p));
    if ve {
        // VE1 is New Brunswick or Nova Scotia
        if digit == 1 && !call.starts_with("VO") && !call.starts_with("VY") && state == "NB" {
            return true;
        }
        let s = match (&call[..2], digit) {
            ("VO", 2) => "LB",
            ("VO", _) => "NL",
            ("VY", 1) => "YT",
            ("VY", 2) => "PE",
            ("VY", 0) => "NU",
            (_, 1) => "NS",
            (_, 2) => "QC",
            (_, 3) => "ON",
            (_, 4) => "MB",
            (_, 5) => "SK",
            (_, 6) => "AB",
            (_, 7) => "BC",
            (_, 8) => "NT",
            (_, 9) => "NB",
            _ => return false,
        };
        return s == state;
    }
    is_wve(call) && AREAS[digit as usize].contains(&state)
}

/// East coast: the polar path from Japan, where auroral flutter is heard.
pub fn east_coast(call: &str) -> bool {
    let digit = call.chars().find(|c| c.is_ascii_digit()).and_then(|c| c.to_digit(10)).unwrap_or(0);
    if call.starts_with("VE") || call.starts_with("VA") || call.starts_with("VO") || call.starts_with("VY") {
        return call.starts_with("VO") || matches!(digit, 1 | 2 | 3 | 9);
    }
    matches!(digit, 1 | 2 | 3 | 4 | 8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn states_fit_calls() {
        assert!(fits_call("W1AW", "CT"));
        assert!(!fits_call("W1AW", "TX"));
        assert!(fits_call("K5ZD", "TX"));
        assert!(fits_call("N0AX", "MN"));
        assert!(fits_call("VE3XX", "ON"));
        assert!(!fits_call("VE3XX", "QC"));
        assert!(fits_call("VO1AA", "NL"));
        assert!(fits_call("VO2AA", "LB"));
        assert!(!fits_call("VO2AA", "NL"));
        assert!(fits_call("W3LPL", "DC"));
        assert!(fits_call("VE1AA", "NB") && fits_call("VE1AA", "NS") && fits_call("VE9AA", "NB"));
        assert!(fits_call("VY2AA", "PE") && fits_call("VY0AA", "NU") && fits_call("VY1AA", "YT") && fits_call("VE8AA", "NT"));
        assert_eq!(STATES.len(), US_N + 14);
        assert!(STATES[..US_N].contains(&"DC") && !STATES[..US_N].contains(&"NB"));
        assert!(!fits_call("JA1ABC", "CA"));
    }

    #[test]
    fn wve_calls() {
        for c in ["W1AW", "K3LR", "N2IC", "AA1K", "KD4ABC", "VE3EJ", "VA7ST", "VO1MP", "VY2ZM"] {
            assert!(is_wve(c), "{c}");
        }
        for c in ["KH6LC", "KL7RA", "KP4AA", "AH6A", "JA1ABC", "W1AW/KH6", "DL1ABC", "AM1A", "NP3D"] {
            assert!(!is_wve(c), "{c}");
        }
        for c in ["N99FC", "KB1FVDG", "N73EMN", "KT26BJ", "W1"] {
            assert!(!is_wve(c) && wve_prefix(c), "{c}");
        }
        let mut r = Rng::new(1);
        for _ in 0..1000 {
            let c = wve_call(&mut r);
            assert!(is_wve(&c), "{c}");
            assert!(STATES.contains(&state_of(&mut r, &c).as_str()), "{c}");
        }
    }

    #[test]
    fn distributions_follow_rbn() {
        let c = Contest { snr_shift: 0.0, ..Contest::default() };
        let mut r = Rng::new(2);
        let mut s: Vec<f64> = (0..20000).map(|_| c.snr(&mut r) + 7.0).collect();
        s.sort_by(f64::total_cmp);
        // RBN median 16 dB in 500 Hz; the extended tail pulls it down a little
        assert!((s[10000] - 15.5).abs() < 1.5, "{}", s[10000]);
        let mut w: Vec<f64> = (0..20000).map(|_| c.wpm(&mut r)).collect();
        w.sort_by(f64::total_cmp);
        assert!((w[10000] - 29.5).abs() < 1.0, "{}", w[10000]);
    }

    #[test]
    fn ja_calls_as_issued() {
        let mut r = Rng::new(1);
        let (mut two, mut k7) = (0, 0);
        for _ in 0..20000 {
            let (c, area) = ja_call(&mut r);
            assert!(crate::demo::is_call(&c, ""), "{c}");
            let (pre, d, s) = (&c[..2], c.as_bytes()[2] - b'0', &c[3..]);
            if s.len() == 2 {
                assert_eq!(pre, "JA", "{c}");
                two += 1;
            } else {
                assert_eq!(s.len(), 3, "{c}");
            }
            if pre.starts_with('7') {
                assert!((1..=4).contains(&d) && area == 1, "{c}");
                k7 += 1;
            } else {
                assert_eq!(d, area, "{c}");
            }
            // not issued yet
            let &(_, _, full, newest) = JA_AREAS.iter().find(|x| x.0 == area).unwrap();
            if let Some(i) = JA_PREFIXES.iter().position(|p| *p == pre) {
                assert!(i < full || (i == full && s <= newest), "{c}");
            }
        }
        assert!(two > 100 && k7 > 500, "{two} {k7}");
    }

    #[test]
    fn ja_exchanges_vary_by_station() {
        let mut n = std::collections::HashMap::new();
        for i in 0..20000 {
            let call = format!("JA{}{:03}", i % 10, i);
            let x = ja_exchange(&call);
            assert_eq!(x, ja_exchange(&call));
            let (rst, p) = x.split_once(' ').unwrap();
            assert!(!STATES.contains(&p), "{p} is a state");
            *n.entry(rst.to_string()).or_insert(0) += 1;
            *n.entry(p.to_string()).or_insert(0) += 1;
        }
        let share = |k: &str| n[k] as f64 / 20000.0;
        assert!((share("599") - 0.1).abs() < 0.02 && (share("ATT") - 0.24).abs() < 0.02 && (share("KW") - 0.125).abs() < 0.02, "{n:?}");
        // every form turns up, and the two reports
        assert_eq!(n.len(), JA_POWER.iter().map(|x| x.1.len()).sum::<usize>() + 2);
    }
}
