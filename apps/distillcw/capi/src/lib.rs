//! DistillCW's receiver behind a C API. The header is `include/distillcw.h`; the guide is
//! docs/en/integration.md, section 2.
//!
//! One `dcw_rx` is DistillCW's `Engine`: audio at any rate in, channels opened on the
//! stations it finds (or one, in Single mode), each with its own channel filter and streaming
//! decoder; characters out as events. Every function catches panics and reports failure
//! through its return value and `dcw_last_error`.

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use distillcw_core::decoder::Model;
use distillcw_core::engine::{Config, Engine, Mode, OUT_PITCH, filter_band};
use distillcw_core::keying::{UnitLearner, carrier};
use distillcw_core::resample::Resampler;

const BUILTIN: &[u8] = include_bytes!("../../../../models/s3/h0/h0.dcwt");

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: impl std::fmt::Display) {
    let s = CString::new(msg.to_string().replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = s);
}

/// Runs `f`, turning an error or a panic into `fail` with `dcw_last_error` set.
fn guard<T>(fail: T, f: impl FnOnce() -> Result<T, String>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            set_error(e);
            fail
        }
        Err(p) => {
            let msg = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned());
            set_error(format!("internal error: {}", msg.unwrap_or_default()));
            fail
        }
    }
}

/// The model: shared, read-only. Free it with `dcw_model_free` (receivers keep their own
/// reference, so it may be freed before them).
pub struct DcwModel(Arc<Model>);

/// One character, or a word gap (`text` = " ").
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DcwChar {
    /// the channel it was decoded on
    pub channel: u64,
    /// the channel's audio frequency when it was put out, Hz
    pub freq: f64,
    /// when it was sent, in seconds of audio pushed (the decoder's frame, the channel filter's
    /// delay taken off)
    pub t: f64,
    /// the decoder's probability for it, 0-1
    pub prob: f32,
    /// UTF-8, NUL-terminated
    pub text: [c_char; 8],
}

/// An open channel.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DcwChannel {
    pub id: u64,
    /// audio frequency, Hz (follows the station's drift)
    pub freq: f64,
    /// the carrier's level over the last second, dB (relative; for comparing channels)
    pub level_db: f64,
    /// how long the carrier has been off, s (0.1 s steps); -1 when the channel holds nothing
    /// 6 dB over its floor
    pub off_s: f64,
    /// 1: the channel is held (Single mode's station); 0: it closes after 20 s of silence
    pub pinned: c_int,
}

pub struct DcwRx {
    engine: Engine,
    rs: Resampler,
    pending: std::collections::VecDeque<DcwChar>,
    /// stream times when we could not hear (our own transmissions): characters inside are dropped
    deaf: Vec<(f64, f64)>,
    /// each channel's unit, learnt from its copy
    units: std::collections::HashMap<u64, UnitLearner>,
}

fn text8(s: &str) -> [c_char; 8] {
    let mut out = [0 as c_char; 8];
    for (o, b) in out.iter_mut().zip(s.bytes().take(7)) {
        *o = b as c_char;
    }
    out
}

impl DcwRx {
    /// Moves the new characters of every channel into `pending`, and drops what the caller
    /// does not read (the waterfall, the display spectrogram, finished lines) so memory stays
    /// bounded on a long run.
    fn collect(&mut self) {
        let e = &mut self.engine;
        e.wf_rows.clear();
        e.closed.clear();
        let now = e.t();
        self.deaf.retain(|&(_, b)| b > now - 30.0);
        for ch in e.channels.iter_mut() {
            if let Some(evs) = ch.dec.events.as_mut() {
                for ev in std::mem::take(evs) {
                    let t = ch.frame_time(ev.frame);
                    if self.deaf.iter().any(|&(a, b)| t >= a && t <= b) {
                        continue;
                    }
                    if let Some(c) = ev.ch.chars().next() {
                        self.units.entry(ch.id).or_default().push(t, c);
                    }
                    self.pending.push_back(DcwChar { channel: ch.id, freq: ch.f, t, prob: ev.prob, text: text8(&ev.ch) });
                }
            } else {
                ch.dec.events = Some(vec![]);
            }
            ch.dec.spec_out.clear();
            let n = ch.lines.len();
            if n > 1 {
                ch.lines.drain(..n - 1);
            }
        }
        let open: std::collections::HashSet<u64> = e.channels.iter().map(|c| c.id).collect();
        self.units.retain(|id, _| open.contains(id));
        // a reader that never polls must not grow memory without bound
        while self.pending.len() > 100_000 {
            self.pending.pop_front();
        }
    }
}

unsafe fn rx_mut<'a>(rx: *mut DcwRx) -> Result<&'a mut DcwRx, String> {
    unsafe { rx.as_mut() }.ok_or_else(|| "null receiver".to_string())
}

/// The last error on this thread, or "" (valid until the next call on this thread).
#[unsafe(no_mangle)]
pub extern "C" fn dcw_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// The library's version, e.g. "0.4.1".
#[unsafe(no_mangle)]
pub extern "C" fn dcw_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// The model built into the library (H0b). `int8` nonzero: int8, as DistillCW's apps run it
/// (twice as fast, the same copy); 0: float32. NULL on error.
#[unsafe(no_mangle)]
pub extern "C" fn dcw_model_builtin(int8: c_int) -> *mut DcwModel {
    guard(std::ptr::null_mut(), || {
        let m = if int8 != 0 { Model::from_dcwt_int8(BUILTIN) } else { Model::from_dcwt(BUILTIN) };
        Ok(Box::into_raw(Box::new(DcwModel(m.map_err(|e| e.to_string())?))))
    })
}

/// A model from a `.dcwt` file. NULL on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_model_load(path: *const c_char, int8: c_int) -> *mut DcwModel {
    guard(std::ptr::null_mut(), || {
        if path.is_null() {
            return Err("null path".into());
        }
        let p = unsafe { CStr::from_ptr(path) }.to_str().map_err(|e| e.to_string())?;
        let m = Model::load_as(p, int8 == 0).map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(DcwModel(m))))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_model_free(m: *mut DcwModel) {
    if !m.is_null() {
        drop(unsafe { Box::from_raw(m) });
    }
}

/// A receiver for audio at `sample_rate` Hz (mono float), in Skimmer mode over 300-1500 Hz
/// with up to 12 channels, our own transmission detected from the audio. NULL on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_new(model: *const DcwModel, sample_rate: f64) -> *mut DcwRx {
    guard(std::ptr::null_mut(), || {
        let m = unsafe { model.as_ref() }.ok_or("null model")?;
        if !(sample_rate >= 3200.0 && sample_rate <= 384_000.0) {
            return Err(format!("sample rate {sample_rate} Hz: 3200 to 384000"));
        }
        let mut engine = Engine::new(m.0.clone(), Config::default());
        engine.record_events = true;
        Ok(Box::into_raw(Box::new(DcwRx { engine, rs: Resampler::new(sample_rate), pending: Default::default(), deaf: vec![], units: Default::default() })))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_free(rx: *mut DcwRx) {
    if !rx.is_null() {
        drop(unsafe { Box::from_raw(rx) });
    }
}

/// The radio's IF filter: `width` Hz (at -6 dB) around `pitch` Hz. The receiver then looks
/// for stations only inside it, with as many channels as it can hold (a band wider than the
/// filter opens channels on noise). 0, or -1 on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_set_filter(rx: *mut DcwRx, pitch: f64, width: f64) -> c_int {
    guard(-1, || {
        let r = unsafe { rx_mut(rx) }?;
        if !(pitch > 0.0 && width > 0.0) {
            return Err("pitch and width must be positive".into());
        }
        let cfg = &mut r.engine.cfg;
        (cfg.lo, cfg.hi, cfg.max_channels) = filter_band(pitch, width, cfg.bw);
        Ok(0)
    })
}

/// Skimmer mode: a channel on every station found. 0, or -1 on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_set_skimmer(rx: *mut DcwRx) -> c_int {
    guard(-1, || {
        let r = unsafe { rx_mut(rx) }?;
        r.engine.cfg.single_switch = None;
        r.engine.set_skimmer();
        Ok(0)
    })
}

/// Single mode on the station at `freq` Hz (one channel, held). Returns the channel's id
/// (positive), or 0 on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_set_single(rx: *mut DcwRx, freq: f64) -> u64 {
    guard(0, || {
        let r = unsafe { rx_mut(rx) }?;
        r.collect();
        r.engine.cfg.single_switch = None;
        r.engine.set_single(freq).map_err(|e| e.to_string())
    })
}

/// Single mode, automatic: locks onto the next station to appear and, when `follow` is
/// nonzero, moves to whoever sends elsewhere once the station has been off 1.2 s (the other
/// side of a QSO). 0, or -1 on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_set_single_auto(rx: *mut DcwRx, follow: c_int) -> c_int {
    guard(-1, || {
        let r = unsafe { rx_mut(rx) }?;
        r.collect();
        r.engine.cfg.single_switch = (follow != 0).then_some(1.2);
        r.engine.set_single_auto();
        Ok(0)
    })
}

/// Whether the receiver looks for our own transmission in the audio (on by default: a
/// transceiver's receive audio drops while it sends, and the receiver fills the gap so the
/// decoders hear on). Turn it off for an SDR or a remote receiver that hears the band all
/// along. 0, or -1 on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_set_tx_detect(rx: *mut DcwRx, on: c_int) -> c_int {
    guard(-1, || {
        unsafe { rx_mut(rx) }?.engine.cfg.tx_detect = on != 0;
        Ok(0)
    })
}

/// Characters sent between `t0` and `t1` (stream time, s) are dropped: the time we could
/// not hear, from our first element to the break-in delay after our last. Call it as soon as
/// the times are known (characters already polled are not taken back). 0, or -1 on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_set_deaf(rx: *mut DcwRx, t0: f64, t1: f64) -> c_int {
    guard(-1, || {
        let r = unsafe { rx_mut(rx) }?;
        r.deaf.push((t0.min(t1), t0.max(t1)));
        r.pending.retain(|c| !(c.t >= t0.min(t1) && c.t <= t0.max(t1)));
        Ok(0)
    })
}

/// Feed `n` samples (mono, float, at the receiver's rate, any block size). Feed without gaps:
/// push zeros for audio that was lost. Runs the model: call it from a worker thread, not from
/// the audio callback. 0, or -1 on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_push(rx: *mut DcwRx, samples: *const f32, n: usize) -> c_int {
    guard(-1, || {
        let r = unsafe { rx_mut(rx) }?;
        if n == 0 {
            return Ok(0);
        }
        if samples.is_null() {
            return Err("null samples".into());
        }
        let x = unsafe { std::slice::from_raw_parts(samples, n) };
        let y = r.rs.process(x);
        r.engine.push(&y).map_err(|e| e.to_string())?;
        r.collect();
        Ok(0)
    })
}

/// At the end of a recording: runs the last audio through (1.5 s of silence). 0, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_flush(rx: *mut DcwRx) -> c_int {
    guard(-1, || {
        let r = unsafe { rx_mut(rx) }?;
        r.engine.flush().map_err(|e| e.to_string())?;
        r.collect();
        Ok(0)
    })
}

/// Stream time: seconds of audio pushed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_time(rx: *const DcwRx) -> f64 {
    unsafe { rx.as_ref() }.map_or(-1.0, |r| r.engine.t())
}

/// Takes up to `max` decoded characters, oldest first, into `out`; returns how many. These
/// are final: the decoder will not change them.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_poll(rx: *mut DcwRx, out: *mut DcwChar, max: usize) -> usize {
    guard(0, || {
        let r = unsafe { rx_mut(rx) }?;
        if out.is_null() {
            return Ok(0);
        }
        let k = max.min(r.pending.len());
        let out = unsafe { std::slice::from_raw_parts_mut(out, k) };
        for o in out.iter_mut() {
            *o = r.pending.pop_front().unwrap();
        }
        Ok(k)
    })
}

/// The open channels, up to `max`, into `out`; returns how many there are (which may be more
/// than `max`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_channels(rx: *const DcwRx, out: *mut DcwChannel, max: usize) -> usize {
    guard(0, || {
        let r = unsafe { rx.as_ref() }.ok_or("null receiver")?;
        let chs = &r.engine.channels;
        if !out.is_null() {
            let out = unsafe { std::slice::from_raw_parts_mut(out, max.min(chs.len())) };
            for (o, ch) in out.iter_mut().zip(chs) {
                *o = DcwChannel {
                    id: ch.id,
                    freq: ch.f,
                    level_db: ch.level_db,
                    off_s: ch.off_for(6.0).unwrap_or(-1.0),
                    pinned: ch.pinned as c_int,
                };
            }
        }
        Ok(chs.len())
    })
}

/// The station's keying on channel `id`: how long his carrier has been off (`off_s`) and his
/// unit (`unit_s`, a dot's length, 1.2 / wpm). Once an over of his has been copied (4
/// characters or more over 1 s or more), as the S&P demo reads it: his unit from that copy,
/// his carrier at 5 ms from the channel filter (his pitch within 25 Hz, his level within 6 dB,
/// following fading). Before that, from the decoder's 15 ms frames, the unit rough (0.6-2
/// times the true one). 2: from his copy; 1: rough; 0: not known (too few elements, or no
/// keying clear of the noise); -1: error. `off_s` is as of the channel filter's output, which
/// lags the audio pushed by its delay (about 45 ms).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_keying(rx: *const DcwRx, id: u64, off_s: *mut f64, unit_s: *mut f64) -> c_int {
    guard(-1, || {
        let r = unsafe { rx.as_ref() }.ok_or("null receiver")?;
        let ch = r.engine.channels.iter().find(|c| c.id == id).ok_or(format!("no channel {id}"))?;
        let learnt = r.units.get(&id).and_then(|u| u.unit());
        let (got, how) = match learnt.and_then(|u| carrier(ch, Some(u))) {
            Some(k) => (Some(k), 2),
            None => (ch.dec.keying_at(Some(OUT_PITCH)), 1),
        };
        let Some((off, unit)) = got else { return Ok(0) };
        unsafe {
            if let Some(p) = off_s.as_mut() {
                *p = off;
            }
            if let Some(p) = unit_s.as_mut() {
                *p = unit;
            }
        }
        Ok(how)
    })
}

/// The peek: the characters channel `id`'s decoder would still put out if nothing more were
/// sent, 0.5-1 s before it does. Call it once the station's carrier is off (`dcw_rx_keying`,
/// `off_s` of at least 1.5 units after a word that ends his over); while he sends they are a
/// guess. Up to `max` into `out`; returns how many. The decoder is not changed: the same
/// characters come later from `dcw_rx_poll`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_peek(rx: *const DcwRx, id: u64, out: *mut DcwChar, max: usize) -> usize {
    guard(0, || {
        let r = unsafe { rx.as_ref() }.ok_or("null receiver")?;
        let ch = r.engine.channels.iter().find(|c| c.id == id).ok_or(format!("no channel {id}"))?;
        let end = ch.dec.heard_end_frame();
        let evs: Vec<DcwChar> = ch
            .dec
            .peek()
            .map_err(|e| e.to_string())?
            .into_iter()
            .filter(|e| e.frame < end)
            .map(|e| DcwChar { channel: ch.id, freq: ch.f, t: ch.frame_time(e.frame), prob: e.prob, text: text8(&e.ch) })
            .collect();
        if !out.is_null() {
            let out = unsafe { std::slice::from_raw_parts_mut(out, max.min(evs.len())) };
            out.copy_from_slice(&evs[..out.len()]);
        }
        Ok(evs.len().min(max))
    })
}

/// 1 in Single mode, 0 in Skimmer mode.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dcw_rx_is_single(rx: *const DcwRx) -> c_int {
    unsafe { rx.as_ref() }.map_or(0, |r| matches!(r.engine.mode, Mode::Single) as c_int)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `text` keyed at `wpm` on `hz`, at `fs`, with a little noise; `pad` s of noise each side.
    fn cw(text: &str, wpm: f64, hz: f64, fs: f64, pad: f64) -> Vec<f32> {
        let code = |c: char| match c {
            'C' => "-.-.", 'Q' => "--.-", 'T' => "-", 'E' => ".", 'S' => "...", 'J' => ".---",
            'A' => ".-", '1' => ".----", 'B' => "-...", _ => "",
        };
        let mut on = vec![];
        let u = 1.2 / wpm;
        on.extend(std::iter::repeat_n(false, (pad / u) as usize));
        for (wi, w) in text.split(' ').enumerate() {
            if wi > 0 {
                on.extend([false; 4]);
            }
            for c in w.chars() {
                for e in code(c).chars() {
                    on.extend(std::iter::repeat_n(true, if e == '-' { 3 } else { 1 }));
                    on.push(false);
                }
                on.extend([false; 2]);
            }
        }
        on.extend(std::iter::repeat_n(false, (pad / u) as usize));
        let n = (u * fs) as usize;
        let mut seed = 1u64;
        let mut noise = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5) as f32 * 0.05
        };
        on.iter()
            .flat_map(|&b| std::iter::repeat_n(b, n))
            .enumerate()
            .map(|(i, b)| if b { 0.3 * (2.0 * std::f64::consts::PI * hz * i as f64 / fs).sin() as f32 } else { 0.0 } + noise())
            .collect()
    }

    fn text(evs: &[DcwChar]) -> String {
        let s: String = evs.iter().map(|e| unsafe { CStr::from_ptr(e.text.as_ptr()) }.to_str().unwrap().to_string()).collect();
        s.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    fn run(rx: *mut DcwRx, x: &[f32], fs: f64) -> Vec<DcwChar> {
        let mut got = vec![];
        let mut buf = [DcwChar { channel: 0, freq: 0.0, t: 0.0, prob: 0.0, text: [0; 8] }; 64];
        for b in x.chunks((fs / 10.0) as usize) {
            assert_eq!(unsafe { dcw_rx_push(rx, b.as_ptr(), b.len()) }, 0);
            loop {
                let k = unsafe { dcw_rx_poll(rx, buf.as_mut_ptr(), buf.len()) };
                if k == 0 {
                    break;
                }
                got.extend_from_slice(&buf[..k]);
            }
        }
        got
    }

    #[test]
    fn skimmer_single_peek_deaf() {
        let fs = 48000.0;
        let m = dcw_model_builtin(1);
        assert!(!m.is_null());
        let x = cw("CQ TEST JA1ABC", 25.0, 700.0, fs, 1.0);

        // Skimmer: the station found and read
        let rx = unsafe { dcw_rx_new(m, fs) };
        unsafe { dcw_rx_set_tx_detect(rx, 0) };
        let got = run(rx, &x, fs);
        assert_eq!(text(&got), "CQ TEST JA1ABC");
        assert!(got.iter().all(|e| (e.freq - 700.0).abs() < 15.0));
        unsafe { dcw_rx_free(rx) };

        // Single on 700 Hz; the peek gives the last characters before the final copy
        let rx = unsafe { dcw_rx_new(m, fs) };
        unsafe { dcw_rx_set_tx_detect(rx, 0) };
        let id = unsafe { dcw_rx_set_single(rx, 700.0) };
        assert!(id > 0);
        let end = x.len() - (0.9 * fs) as usize; // 0.1 s after he stops (1 s of noise follows)
        let mut got = run(rx, &x[..end], fs);
        let mut pk = [DcwChar { channel: 0, freq: 0.0, t: 0.0, prob: 0.0, text: [0; 8] }; 64];
        let np = unsafe { dcw_rx_peek(rx, id, pk.as_mut_ptr(), pk.len()) };
        assert!(np > 0, "the peek has his last characters");
        let early = format!("{}{}", got.iter().map(|e| unsafe { CStr::from_ptr(e.text.as_ptr()) }.to_str().unwrap()).collect::<String>(), text(&pk[..np]));
        assert!(early.replace(' ', "").ends_with("JA1ABC"), "{early}");
        got.extend(run(rx, &x[end..], fs));
        unsafe { dcw_rx_flush(rx) };
        assert_eq!(text(&got), "CQ TEST JA1ABC");
        unsafe { dcw_rx_free(rx) };

        // characters inside a deaf span are dropped
        let rx = unsafe { dcw_rx_new(m, fs) };
        unsafe { dcw_rx_set_tx_detect(rx, 0) };
        unsafe { dcw_rx_set_deaf(rx, 0.0, 3.0) };
        let got = run(rx, &x, fs);
        assert!(got.iter().all(|e| e.t > 3.0));
        assert!(text(&got).ends_with("JA1ABC") && !text(&got).starts_with("CQ"), "{}", text(&got));
        unsafe { dcw_rx_free(rx) };
        unsafe { dcw_model_free(m) };
    }

    /// Once an over is copied, the unit is his (1.2 / wpm) and his carrier's off time true,
    /// from 15 to 35 wpm.
    #[test]
    fn keying_from_the_copy() {
        let fs = 8000.0;
        let m = dcw_model_builtin(1);
        for wpm in [15.0, 25.0, 35.0] {
            let rx = unsafe { dcw_rx_new(m, fs) };
            unsafe { dcw_rx_set_tx_detect(rx, 0) };
            let id = unsafe { dcw_rx_set_single(rx, 700.0) };
            let x = cw("CQ TEST JA1ABC", wpm, 700.0, fs, 1.0);
            // twice: the first over teaches his unit; 0.3 s after he stops the second time
            run(rx, &x, fs);
            // his last element ends 3 + floor(pad / unit) units before the end
            let u = 1.2 / wpm;
            let stop = x.len() - ((3.0 + (1.0 / u).floor()) * (u * fs).floor()) as usize;
            run(rx, &x[..stop + (0.3 * fs) as usize], fs);
            let (mut off, mut unit) = (0.0, 0.0);
            let how = unsafe { dcw_rx_keying(rx, id, &mut off, &mut unit) };
            eprintln!("{wpm} wpm: how {how}, unit {:.1} ms (true {:.1}), off {off:.3} s", unit * 1e3, 1200.0 / wpm);
            assert_eq!(how, 2);
            assert!((unit * wpm / 1.2 - 1.0).abs() < 0.15, "{wpm} wpm: unit {unit}");
            // the channel filter's output lags the audio by its delay (about 45 ms)
            assert!((off - 0.255).abs() < 0.025, "{wpm} wpm: off {off}");
            unsafe { dcw_rx_free(rx) };
        }
        unsafe { dcw_model_free(m) };
    }

    #[test]
    fn errors_are_reported() {
        assert!(unsafe { dcw_model_load(c"/nonexistent.dcwt".as_ptr(), 1) }.is_null());
        let e = unsafe { CStr::from_ptr(dcw_last_error()) }.to_str().unwrap().to_string();
        assert!(e.contains("nonexistent"), "{e}");
        let m = dcw_model_builtin(1);
        assert!(unsafe { dcw_rx_new(m, 100.0) }.is_null());
        assert_eq!(unsafe { dcw_rx_push(std::ptr::null_mut(), std::ptr::null(), 1) }, -1);
        unsafe { dcw_model_free(m) };
    }

    /// Ten minutes of keying keep the receiver's per-channel histories bounded.
    #[test]
    fn memory_stays_bounded() {
        let fs = 8000.0;
        let m = dcw_model_builtin(1);
        let rx = unsafe { dcw_rx_new(m, fs) };
        unsafe { dcw_rx_set_tx_detect(rx, 0) };
        let x = cw("CQ TEST JA1ABC", 25.0, 700.0, fs, 1.0);
        let mut sizes = vec![];
        for _ in 0..60 {
            run(rx, &x, fs);
            let r = unsafe { &*rx };
            sizes.push(r.engine.channels.iter().map(|c| c.dec.spec_out.len() + c.lines.len()).sum::<usize>() + r.pending.len() + r.engine.wf_rows.len());
        }
        assert!(sizes.iter().all(|&s| s < 2000), "{sizes:?}");
        unsafe { dcw_rx_free(rx) };
        unsafe { dcw_model_free(m) };
    }
}
