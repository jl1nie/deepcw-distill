"""A receiver's audio at 8 kHz, as an IC-705 sends it over its network remote, for testing the
CoreS3 decoder on the air's conditions without the air (docs/ja/wifi_eval.md).

Training audio (synth.py, pileup.py) is mostly white noise and electronic keying at 3200 Hz.
Here each scene is what a CW receiver puts out while one station is tuned in:

  stations (keying, fading) + band noise (level steps, QRN)
    -> the rig's CW filter (500 Hz or 1 kHz, sharp, a little off centre)
    -> the rig's AGC (off, FAST, MID, SLOW, with or without hang), after the filter as in the radio
    -> 16-bit audio at 8 kHz

Keying is an electronic keyer, a straight key (hand) or a bug (dits by the machine, dahs by
hand). Fading is Watterson (CCIR good/moderate/poor, and flutter) and slow deep QSB. Carriers
are left out on purpose.

Levels use DeepCW's SNR scale: average signal power at ~50 % keying duty against noise in
2500 Hz. Everything is numpy only.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from . import synth
from .pileup import EXCHANGE

FS = 8000
PROSIGNS = {"BK", "KN", "AR", "SK"}

# Factors of a scene and the values a sweep goes through. The baseline is the first value
# of each: 0 dB, AGC FAST, no fading, a keyer, flat noise, no QRM, 500 Hz, a clean start.
FACTORS: dict[str, list] = {
    "snr": [0.0, -12.0, -9.0, -6.0, -3.0, 5.0, 10.0, 20.0],
    "agc": ["fast", "off", "mid", "slow", "slow_hang"],
    "fading": ["none", "good", "moderate", "poor", "flutter", "deep_qsb"],
    "keying": ["keyer", "hand", "bug"],
    "noise": ["flat", "steps", "qrn"],
    "qrm": ["none", "weaker", "stronger"],
    "filter": [500, 1000],
    "start": ["clean", "mid"],
    # the wanted station off the receiver's pitch (Hz, either side): not zero-beat
    "detune": [0, 30, 60, 100],
}
BASELINE = {k: v[0] for k, v in FACTORS.items()}

# AGC time constants (s): attack, decay, hang. The IC-705's CW defaults are about
# FAST 0.1 s, MID 0.5 s, SLOW 1.2 s (each settable 0.1-6 s); hang is added for radios that have it.
AGC = {
    "off": None,
    "fast": (0.002, (0.08, 0.2), 0.0),
    "mid": (0.002, (0.4, 0.8), 0.0),
    "slow": (0.002, (1.2, 3.0), 0.0),
    "slow_hang": (0.002, (1.2, 3.0), (0.3, 1.0)),
}

# Watterson paths: (Doppler spread Hz, delay ms)
FADING = {"none": (0.0, 0.0), "good": (0.1, 0.5), "moderate": (0.5, 1.0), "poor": (1.0, 2.0), "flutter": (10.0, 0.5)}


@dataclass
class Tx:
    """One transmission: the label covers the words wholly inside the scene."""
    station: int
    target: bool          # on the receiver's pitch: the decoder should read it
    f0: float
    t0: float             # s, first labelled word's start
    t1: float             # s, last labelled word's end
    text: str
    wpm: float
    keying: str
    snr_db: float


@dataclass
class Scene:
    audio: np.ndarray     # float32, +/-1 full scale
    pitch: float          # the receiver's CW pitch (where the wanted station sits)
    cond: dict
    txs: list[Tx] = field(default_factory=list)
    clipped: float = 0.0  # share of samples at full scale
    # our own transmissions (running CQ scenes): (start, end) s, the receiver muted between,
    # end being when the radio is back on receive (after the break-in delay)
    ours: list[tuple[float, float]] = field(default_factory=list)
    # the radio's dial (tuning scenes): (time s, offset Hz from the scene's start), a step each
    # time it changes, as CI-V would read it
    dial: list[tuple[float, float]] = field(default_factory=list)

    def manifest(self) -> dict:
        m = {"pitch": self.pitch, "cond": self.cond, "clipped": self.clipped,
             "txs": [asdict(t) for t in self.txs]}
        if self.ours:
            m["tx"] = [[round(a, 3), round(b, 3)] for a, b in self.ours]
        if self.dial:
            m["dial"] = [[round(a, 3), round(b, 1)] for a, b in self.dial]
        return m


# ---------------------------------------------------------------------------- keying

@dataclass
class Fist:
    """How one operator sends."""
    kind: str             # keyer, hand, bug
    wpm: float
    dah: float = 3.0      # dah length in dits
    weight: float = 0.0   # extra mark length, dits (taken from the following space)
    jitter: float = 0.0   # std of hand-made elements, dits
    char_gap: float = 3.0
    word_gap: float = 7.0
    gap_jitter: float = 0.0   # std of hand-timed gaps, fraction
    drift: float = 0.0    # std of the slow speed wander, fraction
    rise_ms: float = 4.0


# the wanted station's speed by keying: a straight key is slower, a bug as fast as a keyer
WPM = {"keyer": (16, 28), "hand": (12, 20), "bug": (18, 28)}


def draw_fist(r: np.random.Generator, kind: str, wpm: float) -> Fist:
    f = _draw_fist(r, kind, wpm)
    # a letter gap stays clearly shorter than a word gap, or the label's spaces are a guess
    f.word_gap = max(f.word_gap, f.char_gap + 2.5)
    return f


def _draw_fist(r: np.random.Generator, kind: str, wpm: float) -> Fist:
    if kind == "keyer":
        return Fist(kind, wpm, dah=3.0, weight=float(r.uniform(-0.05, 0.1)), word_gap=7.0 * float(r.uniform(0.6, 1.0)),
                    gap_jitter=float(r.uniform(0.03, 0.12)), rise_ms=float(r.uniform(2.0, 6.0)))
    if kind == "hand":
        return Fist(kind, wpm, dah=float(r.uniform(2.6, 4.0)), weight=float(r.uniform(-0.15, 0.3)),
                    jitter=float(r.uniform(0.08, 0.2)), char_gap=3.0 * float(r.uniform(1.0, 1.8)),
                    word_gap=7.0 * float(r.uniform(0.8, 1.6)), gap_jitter=float(r.uniform(0.15, 0.3)),
                    drift=float(r.uniform(0.04, 0.10)), rise_ms=float(r.uniform(3.0, 8.0)))
    if kind == "bug":
        return Fist(kind, wpm, dah=float(r.uniform(3.0, 4.5)), weight=float(r.uniform(-0.05, 0.2)),
                    jitter=float(r.uniform(0.08, 0.15)), char_gap=3.0 * float(r.uniform(1.0, 1.5)),
                    word_gap=7.0 * float(r.uniform(0.8, 1.4)), gap_jitter=float(r.uniform(0.1, 0.25)),
                    drift=float(r.uniform(0.02, 0.06)), rise_ms=float(r.uniform(2.0, 6.0)))
    raise ValueError(kind)


def keying(r: np.random.Generator, words: list[str], fist: Fist) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Envelope at FS and each word's (start, end) in s. Prosigns are run together."""
    dit0 = 1.2 / fist.wpm
    segs: list[tuple[int, float]] = []
    spans: list[tuple[float, float]] = []
    t = 0.0
    # slow speed wander: a smooth random walk in the dit length, per element
    n_el = sum(len("".join(synth.MORSE[c] for c in w)) * 2 + 2 for w in words) + 8
    wander = np.cumsum(r.standard_normal(n_el)) * fist.drift / math.sqrt(max(n_el, 1)) * 1.5
    wander = np.clip(wander, -0.2, 0.2)
    k = 0

    def dit() -> float:
        return dit0 * (1.0 + float(wander[min(k, n_el - 1)]))

    def put(level: int, dur: float) -> None:
        nonlocal t
        dur = max(dur, 0.25 * dit0)
        segs.append((level, dur))
        t += dur

    for wi, w in enumerate(words):
        if wi:
            put(0, fist.word_gap * dit() * max(0.4, 1.0 + fist.gap_jitter * r.standard_normal()) - fist.weight * dit())
        t_w = t
        codes = ["".join(synth.MORSE[c] for c in w)] if w in PROSIGNS else [synth.MORSE[c] for c in w]
        for ci, code in enumerate(codes):
            if ci:
                put(0, fist.char_gap * dit() * max(0.4, 1.0 + fist.gap_jitter * r.standard_normal()) - fist.weight * dit())
            for si, s in enumerate(code):
                k += 1
                d = dit()
                if si:
                    # the space inside a character: the bug's and keyer's machine, a hand's wrist
                    sp = d - fist.weight * d
                    if fist.kind == "hand" or (fist.kind == "bug" and s == "-"):
                        sp += fist.jitter * d * r.standard_normal()
                    put(0, sp)
                if s == ".":
                    m = d + fist.weight * d
                    if fist.kind == "hand":
                        m += fist.jitter * d * r.standard_normal()
                else:
                    m = fist.dah * d + fist.weight * d
                    if fist.kind in ("hand", "bug"):
                        m += fist.jitter * d * r.standard_normal() * 1.5
                put(1, m)
        spans.append((t_w, t))
    n = [int(round(d * FS)) for _, d in segs]
    env = np.concatenate([np.full(m, lv, np.float32) for (lv, _), m in zip(segs, n)]) if segs else np.zeros(0, np.float32)
    rise = max(1, int(fist.rise_ms * 1e-3 * FS))
    h = np.hanning(2 * rise + 1).astype(np.float32)
    env = np.convolve(env, h / h.sum(), mode="same").astype(np.float32)
    return env, spans


# ---------------------------------------------------------------------------- text

def _words(r: np.random.Generator, n: int) -> list[str]:
    return [str(r.choice(synth.WORDS)) for _ in range(n)]


def over_text(r: np.random.Generator, me: str, other: str, first: bool) -> str:
    """One over of a QSO (or a CQ), as operators send it."""
    u = r.random()
    if first and u < 0.5:
        return f"CQ CQ CQ DE {me} {me} K"
    if u < 0.25:
        return f"{other} DE {me} R TU 5NN 5NN {' '.join(_words(r, 3))} BK"
    if u < 0.5:
        return f"{other} DE {me} GM TNX FER CALL UR RST 599 599 NAME {synth.random_word(r)} {synth.random_word(r)} HW? {other} DE {me} KN"
    if u < 0.75:
        ex = " ".join(str(r.choice(EXCHANGE)) for _ in range(int(r.integers(1, 3))))
        return f"{ex} {' '.join(_words(r, int(r.integers(2, 6))))} {other} DE {me} K"
    return f"R R {other} DE {me} TNX FB QSO 73 TU {other} DE {me} SK"


RST = ["599", "599", "5NN", "5NN", "579", "559", "449", "339"]


def s3_over_text(r: np.random.Generator, me: str, other: str, first: bool) -> str:
    """One over of a chaser working a SOTA/POTA activator (`other`): short overs half the time
    (a call, a report, a sign-off), the other half as over_text (a ragchew's longer overs)."""
    u = r.random()
    rst = str(r.choice(RST))
    name = synth.random_word(r)
    if first or u < 0.12:                      # a chaser opens with their call
        # mostly the call once (POTA's CW guide); a ragchewer's DE ... K now and then
        u = r.random()
        return me if u < 0.8 else f"DE {me}" if u < 0.9 else f"{me} {me}" if u < 0.97 else f"DE {me} {me} K"
    if u < 0.25:
        return f"R R UR {rst} {rst} TU BK"
    if u < 0.37:
        return f"{other} DE {me} GM UR {rst} {rst} OP {name} {name} BK"
    if u < 0.5:
        return f"R TNX {name} 73 GL TU E E"
    return over_text(r, me, other, first)


# ---------------------------------------------------------------------------- channel

def analytic(x: np.ndarray) -> np.ndarray:
    n = len(x)
    X = np.fft.fft(x)
    h = np.zeros(n)
    h[0] = 1
    if n % 2 == 0:
        h[n // 2] = 1
        h[1:n // 2] = 2
    else:
        h[1:(n + 1) // 2] = 2
    return np.fft.ifft(X * h)


def _gain(r: np.random.Generator, n: int, fdop: float) -> np.ndarray:
    """Complex Gaussian gain, Gaussian Doppler spectrum of std ~fdop, unit mean power."""
    dec = 40 if fdop > 2 else 160      # 200 Hz or 50 Hz control rate
    m = n // dec + 4
    w = r.standard_normal(m) + 1j * r.standard_normal(m)
    f = np.fft.fftfreq(m, dec / FS)
    g = np.fft.ifft(np.fft.fft(w) * np.exp(-((f / fdop) ** 2)))
    pos = np.arange(n) / dec
    g = np.interp(pos, np.arange(m), g.real) + 1j * np.interp(pos, np.arange(m), g.imag)
    return g / np.sqrt(np.mean(np.abs(g) ** 2) + 1e-30)


def watterson(x: np.ndarray, r: np.random.Generator, fdop: float, delay_ms: float) -> np.ndarray:
    if fdop <= 0:
        return x
    z = analytic(x.astype(np.float64))
    k = int(round(delay_ms * 1e-3 * FS))
    z2 = np.concatenate([np.zeros(k, complex), z[: len(z) - k]]) if k > 0 else z
    y = (_gain(r, len(z), fdop) * z + _gain(r, len(z), fdop) * z2) / np.sqrt(2.0)
    return np.real(y).astype(np.float32)


def deep_qsb(r: np.random.Generator, n: int, depth_db: float, period_s: float) -> np.ndarray:
    """Slow fading in dB (a smoothed random process, not a sine), unit mean power."""
    m = max(int(n / FS / period_s * 8) + 8, 9)        # at least the smoothing window
    w = r.standard_normal(m)
    k = np.hanning(9)
    w = np.convolve(w, k / k.sum(), mode="same")
    w = (w - w.min()) / max(np.ptp(w), 1e-9)          # 0..1
    db = -depth_db * (1.0 - w)
    g = 10 ** (np.interp(np.arange(n) / n * (m - 1), np.arange(m), db) / 20)
    return (g / np.sqrt(np.mean(g ** 2))).astype(np.float32)


def noise_steps(r: np.random.Generator, n: int) -> np.ndarray:
    """Band noise that changes level now and then (another station's splatter, QRN coming
    up, a change of antenna direction): steps of up to +/-6 dB every 10-60 s, 0.2 s ramps."""
    g = np.zeros(n, np.float32)
    t, lv = 0, 0.0
    while t < n:
        L = int(r.uniform(10, 60) * FS)
        g[t:t + L] = lv
        t += L
        lv = float(np.clip(lv + r.uniform(-6, 6), -6, 6))
    k = np.hanning(int(0.4 * FS) + 1)
    g = np.convolve(g, k / k.sum(), mode="same")
    return (10 ** (g / 20)).astype(np.float32)


def qrn(r: np.random.Generator, n: int, level: float) -> np.ndarray:
    out = np.zeros(n, np.float32)
    for _ in range(r.poisson(n / FS * r.uniform(0.5, 4.0))):
        i = int(r.integers(0, n))
        L = int(r.uniform(0.002, 0.03) * FS)
        b = r.standard_normal(L).astype(np.float32) * np.exp(-np.arange(L) / (L / 4)).astype(np.float32)
        out[i:i + L] += level * float(r.uniform(3, 20)) * b[: n - i]
    return out


def fft_filter(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Linear convolution, same length, centred (linear phase FIR)."""
    n = len(x) + len(h) - 1
    m = 1 << (n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(h, m), m)[:n]
    d = (len(h) - 1) // 2
    return y[d:d + len(x)].astype(np.float32)


def rig_filter(fc: float, bw: float, transition: float = 60.0) -> np.ndarray:
    """A sharp DSP CW filter: Blackman-windowed sinc low-pass of bw/2 moved to fc."""
    taps = int(5.5 * FS / transition) | 1
    k = np.arange(taps) - taps // 2
    lp = np.sinc(bw / FS * k) * (bw / FS) * np.blackman(taps)
    return (2.0 * lp * np.cos(2 * np.pi * fc * k / FS)).astype(np.float64)


def agc(x: np.ndarray, r: np.random.Generator, mode: str, knee: float) -> tuple[np.ndarray, dict]:
    """The receiver's AGC after the filter: peak detector with attack, hang and decay; the
    gain is 1 below `knee` and holds the peak at `knee` above it."""
    spec = AGC[mode]
    if spec is None:
        return x, {}
    attack, decay, hang = spec
    decay = float(r.uniform(*decay))
    hang = float(r.uniform(*hang)) if isinstance(hang, tuple) else hang
    blk = 8                                   # 1 ms
    m = len(x) // blk
    peak = np.abs(x[: m * blk]).reshape(m, blk).max(1)
    a_up = 1.0 - math.exp(-blk / (attack * FS))
    a_dn = math.exp(-blk / (decay * FS))
    h_blocks = int(hang * FS / blk)
    e = np.empty(m)
    lv, held = 0.0, 0
    for i in range(m):
        p = peak[i]
        if p > lv:
            lv += (p - lv) * a_up
            held = h_blocks
        elif held > 0:
            held -= 1
        else:
            lv *= a_dn
        e[i] = lv
    g = np.minimum(1.0, knee / np.maximum(e, 1e-12))
    gs = np.interp(np.arange(len(x)), np.arange(m) * blk + blk / 2, g)
    return (x * gs).astype(np.float32), {"decay_s": round(decay, 3), "hang_s": round(hang, 3)}


# ---------------------------------------------------------------------------- scenes

@dataclass
class _Station:
    idx: int
    call: str
    f0: float
    snr: float
    fist: Fist
    fading: tuple[float, float]
    target: bool


def _lay_over(r: np.random.Generator, sig: np.ndarray, txs: list[Tx], st: _Station, other: str, first: bool,
              t_start: float | None, dur: float, text=None, min_len: float = 8.0) -> tuple[float, float]:
    """Key one over of `st` into its track `sig` from `t_start` (None: the over began before the
    scene, 3-12 s ago) and label the words that are wholly heard. Returns (start, length) s."""
    n = len(sig)
    text = text or over_text
    words = text(r, st.call, other, first).split()
    env, spans = keying(r, words, st.fist)
    while len(env) / FS < min_len:             # short overs get another line
        words += text(r, st.call, other, False).split()
        env, spans = keying(r, words, st.fist)
    length = len(env) / FS
    if t_start is None:                        # cut into it, 3-12 s from its start
        t_start = -min(float(r.uniform(3, 12)), len(env) / FS - 4)
    i0 = int(round(t_start * FS))
    # an over that would run into the last 3 s stops after its last word that fits
    # (the scene ends on noise, and no half-sent word is left for the decoder to guess)
    end_max = n - 3 * FS - i0
    if len(env) > end_max:
        fit = [e0 for _, e0 in spans if e0 * FS + 0.01 * FS <= end_max]
        env = env[: int((fit[-1] + 0.01) * FS)] if fit else env[:0]
    a, b = max(0, i0), min(n, i0 + len(env))
    if b > a:
        sig[a:b] = env[a - i0:b - i0]
        # the words wholly inside the scene (a word cut at the start can't be read; one
        # cut at the end isn't finished), not too near the edges
        keep = [(w, t_start + s0, t_start + e0) for w, (s0, e0) in zip(words, spans)
                if t_start + s0 >= 0.3 and t_start + e0 <= dur - 3.3]
        if keep:
            txs.append(Tx(st.idx, st.target, round(st.f0, 1), round(keep[0][1], 3), round(keep[-1][2], 3),
                          " ".join(w for w, _, _ in keep), round(st.fist.wpm, 1), st.fist.kind, round(st.snr, 1)))
    return t_start, length


def _rig(r: np.random.Generator, rx: np.ndarray, cond: dict, pitch: float, sigma: float) -> tuple[np.ndarray, dict]:
    """Band noise on the antenna's signals, then the rig: CW filter (a little off centre, as
    passband tuning leaves it), AGC and the audio level. Returns the audio (not yet clipped)."""
    n = len(rx)
    noise = r.standard_normal(n).astype(np.float32) * sigma
    if cond["noise"] == "steps":
        noise *= noise_steps(r, n)
    rx = rx + noise
    if cond["noise"] == "qrn":
        rx += qrn(r, n, sigma)
    bw = float(cond["filter"])
    fc = pitch + float(r.uniform(-30, 30))
    y = fft_filter(rx, rig_filter(fc, bw))
    noise_rms = sigma * math.sqrt(bw / (FS / 2))
    knee = noise_rms * float(r.uniform(2.0, 5.0))
    y, agc_info = agc(y, r, cond["agc"], knee)
    # the audio level: the AGC's knee at -12 dBFS (strong signals sit there); without AGC the
    # noise sits where it would at full gain, and strong signals clip as they do on the air
    ref = knee if cond["agc"] != "off" else noise_rms * 3.5
    y = y * np.float32(0.25 / ref)
    return y, dict(filter_centre=round(fc, 1), knee_x_noise=round(knee / noise_rms, 2), **agc_info)


def make_scene(r: np.random.Generator, cond: dict, dur: float = 90.0, pitch: float = 700.0) -> Scene:
    n = int(dur * FS)
    rx = np.zeros(n, np.float32)
    txs: list[Tx] = []
    sigma = 1.0                               # band noise std at full scale before the filter
    fading = cond["fading"]
    fd = FADING.get(fading, (0.0, 0.0))
    det = float(cond.get("detune", 0))
    if det:
        det *= float(r.choice([-1.0, 1.0]))
    stations = [_Station(0, synth.callsign(r), pitch + det + float(r.normal(0, 8)), float(cond["snr"]),
                         draw_fist(r, cond["keying"], float(r.uniform(*WPM[cond["keying"]]))),
                         fd, True)]
    other = synth.callsign(r)
    if cond["qrm"] != "none":
        off = float(r.uniform(100, 250)) * (1 if r.random() < 0.5 else -1)
        if cond["filter"] >= 1000 and r.random() < 0.5:
            off = float(r.uniform(250, 450)) * np.sign(off)
        rel = float(r.uniform(-12, -3)) if cond["qrm"] == "weaker" else float(r.uniform(3, 15))
        stations.append(_Station(1, synth.callsign(r), pitch + off, float(cond["snr"]) + rel,
                                 draw_fist(r, str(r.choice(["keyer", "keyer", "hand", "bug"])), float(r.uniform(15, 30))),
                                 FADING[str(r.choice(["none", "good", "moderate"]))], False))
    for st in stations:
        sig = np.zeros(n, np.float32)
        # overs of 8-40 s with 2-15 s between (the other side's turn); with start "mid" the
        # wanted station's first over began before the scene did
        if st.target and cond["start"] == "mid":
            t_start = None
        else:
            t_start = float(r.uniform(0.5, 3.0) if st.target else r.uniform(0.0, 10.0))
        first = True
        while t_start is None or t_start < dur - 4:
            t_start, length = _lay_over(r, sig, txs, st, other, first, t_start, dur)
            first = False
            t_start += length + float(r.uniform(2, 15))
        drift = float(r.uniform(-2, 2))
        t = np.arange(n) / FS
        ph = 2 * np.pi * np.cumsum(st.f0 + drift * t / dur) / FS + r.random() * 2 * np.pi
        car = np.sin(ph).astype(np.float32)
        ps = sigma ** 2 * 10 ** (st.snr / 10) * 2500.0 / (FS / 2)      # average power at 50 % duty
        x = sig * car * np.float32(math.sqrt(4 * ps))
        if st.target and fading == "deep_qsb":
            x = x * deep_qsb(r, n, float(r.uniform(10, 30)), float(r.uniform(2, 20)))
        x = watterson(x, r, *st.fading)
        rx += x
    y, rig_info = _rig(r, rx, cond, pitch, sigma)
    clipped = float(np.mean(np.abs(y) >= 1.0))
    y = np.clip(y, -1.0, 1.0)
    info = dict(cond, **rig_info)
    txs.sort(key=lambda t: t.t0)
    return Scene(y.astype(np.float32), pitch, info, txs, clipped)


def sweep_conditions() -> list[tuple[str, dict]]:
    """One factor at a time from the baseline."""
    out = [("baseline", dict(BASELINE))]
    for k, vals in FACTORS.items():
        for v in vals[1:]:
            out.append((f"{k}={v}", {**BASELINE, k: v}))
    return out


def random_conditions(r: np.random.Generator) -> dict:
    c = {k: vals[int(r.integers(len(vals)))] for k, vals in FACTORS.items()}
    c["snr"] = float(r.uniform(-12, 20))
    return c


# ---------------------------------------------------------------------------- clean overs after a lead
# For docs/en/model_family_plan.md section 6: strong signals (primary metric 1) and what came
# before a transmission (primary metric 3). One station, a keyer, no fading, QRN or QRM; the
# scene is cut 3.5 s after its last over, so the next scene's lead is what the decoder heard.

def strong_conditions(r: np.random.Generator) -> dict:
    """Overs with prosigns from a strong, clean station (+20 dB) at 20-45 WPM, 2-6 s apart."""
    return {**BASELINE, "family": "strong", "snr": 20.0, "wpm": float(r.uniform(20, 45)),
            "lead": "noise", "lead_s": 0.0, "overs": 0}


def lead_conditions(r: np.random.Generator) -> dict:
    """One over at -3..+20 dB and 16-28 WPM. The caller sets `lead` (noise: nothing keyed;
    carrier: the station's unkeyed tune-up on its own frequency, then 1 s of nothing) and
    `lead_s`; built from the same seed, leads of different lengths give the same over."""
    return {**BASELINE, "family": "lead", "snr": float(r.uniform(-3, 20)), "wpm": float(r.uniform(16, 28)),
            "lead": "noise", "lead_s": 0.0, "overs": 1}


def make_lead_scene(r: np.random.Generator, cond: dict, dur: float = 90.0, pitch: float = 700.0) -> Scene:
    """Overs after `cond["lead_s"]` s of `cond["lead"]`; all `cond["overs"]` (0: as many as fit
    in `dur`). Every draw that shapes the overs comes before anything the lead changes, and the
    noise is drawn for the full `dur`, so a pair differs only by the lead."""
    n = int(dur * FS)
    sigma = 1.0
    # on the pitch: the operator has tuned the station in, and every scene's station sits where
    # the last one did, so the front end's lock is not moved between scenes (that is its test)
    st = _Station(0, synth.callsign(r), pitch, float(cond["snr"]),
                  draw_fist(r, cond["keying"], float(cond["wpm"])), FADING["none"], True)
    other = synth.callsign(r)
    sig = np.zeros(n, np.float32)
    txs: list[Tx] = []
    lead_s = float(cond["lead_s"])
    t, k = lead_s + 0.5, 0
    while t < dur - 4 and (cond["overs"] == 0 or k < cond["overs"]):
        t, length = _lay_over(r, sig, txs, st, other, k == 0, t, dur)
        t += length + float(r.uniform(2, 6))
        k += 1
    drift = float(r.uniform(-2, 2))
    phase0 = r.random() * 2 * np.pi
    if cond["lead"] == "carrier" and lead_s > 1.5:
        a, b = int(0.3 * FS), int((lead_s - 1.0) * FS)
        ramp = np.minimum(1.0, np.minimum(np.arange(b - a), np.arange(b - a)[::-1]) / (0.004 * FS))
        sig[a:b] = ramp.astype(np.float32)
    tt = np.arange(n) / FS
    car = np.sin(2 * np.pi * np.cumsum(st.f0 + drift * tt / dur) / FS + phase0).astype(np.float32)
    ps = sigma ** 2 * 10 ** (st.snr / 10) * 2500.0 / (FS / 2)
    rx = sig * car * np.float32(math.sqrt(4 * ps))
    y, rig_info = _rig(r, rx, cond, pitch, sigma)
    end = int(min(n, (max(x.t1 for x in txs) + 3.5) * FS)) if txs else n
    y = y[:end]
    clipped = float(np.mean(np.abs(y) >= 1.0))
    y = np.clip(y, -1.0, 1.0)
    info = dict(cond, stations=[dict(idx=0, call=st.call, f0=round(st.f0, 1), snr=st.snr, target=True,
                                     keying=st.fist.kind, wpm=round(st.fist.wpm, 1))], **rig_info)
    txs.sort(key=lambda x: x.t0)
    return Scene(y.astype(np.float32), pitch, info, txs, clipped)


# ---------------------------------------------------------------------------- nothing there

EMPTY_KINDS = ("flat", "qrn", "steps", "carriers")


def empty_conditions(kind: str, r: np.random.Generator) -> dict:
    """No station: band noise of one kind (flat, QRN, steps), or flat noise with unkeyed
    carriers (tune-ups, a birdie). For what a model reads when nothing is there (viewpoint 4)."""
    return dict(BASELINE, family="empty", empty=kind, noise="flat" if kind == "carriers" else kind,
                agc=str(r.choice(["fast", "mid", "slow"])), overs=0)


def make_empty_scene(r: np.random.Generator, cond: dict, dur: float = 60.0, pitch: float = 700.0) -> Scene:
    """Noise through the rig and nothing else; with kind 'carriers', tune-ups of 2-20 s every
    5-30 s, half of them within 40 Hz of the pitch (where the single-station front end locks),
    at -5 to +20 dB."""
    n = int(dur * FS)
    sigma = 1.0
    rx = np.zeros(n, np.float32)
    carriers = []
    if cond["empty"] == "carriers":
        ramp = np.hanning(int(0.01 * FS) * 2 + 1)[: int(0.01 * FS)].astype(np.float32)
        t = float(r.uniform(1, 10))
        while t < dur - 3:
            L = float(r.uniform(2, 20))
            a, b = int(t * FS), int(min(dur - 1, t + L) * FS)
            env = np.zeros(n, np.float32)
            env[a:b] = 1.0
            env[a:a + len(ramp)] = ramp
            env[b - len(ramp):b] = ramp[::-1]
            off = float(r.uniform(-40, 40)) if r.random() < 0.5 else float(r.uniform(40, 300)) * float(r.choice([-1.0, 1.0]))
            snr = float(r.uniform(-5, 20))
            rx += _keyed(r, env, pitch + off, snr, Quirks(), sigma)
            carriers.append(dict(f=round(pitch + off, 1), t0=round(a / FS, 2), t1=round(b / FS, 2), snr=round(snr, 1)))
            t = b / FS + float(r.uniform(5, 30))
    y, rig_info = _rig(r, rx, cond, pitch, sigma)
    clipped = float(np.mean(np.abs(y) >= 1.0))
    y = np.clip(y, -1.0, 1.0)
    return Scene(y.astype(np.float32), pitch, dict(cond, stations=[], carrier_list=carriers, **rig_info), [], clipped)


# ---------------------------------------------------------------------------- running CQ

CQ_FADING = ["none", "good", "moderate", "poor", "deep_qsb"]


def cq_conditions(r: np.random.Generator) -> dict:
    """Conditions of a running-CQ scene: as random_conditions, without flutter, QRM (the other
    callers are the QRM), a mid-transmission start or detune (callers are where they are)."""
    c = random_conditions(r)
    c.update(fading=str(r.choice(CQ_FADING)), qrm="none", start="clean", detune=0,
             snr=float(r.uniform(-9, 20)), keying=str(r.choice(["keyer"] * 3 + ["bug", "hand"])))
    return c


def _station_audio(r: np.random.Generator, env: np.ndarray, f0: float, snr: float, fading: str,
                   sigma: float) -> np.ndarray:
    """One transmission's keyed carrier at `snr` (DeepCW's scale), faded."""
    t = np.arange(len(env)) / FS
    car = np.sin(2 * np.pi * f0 * t + r.random() * 2 * np.pi).astype(np.float32)
    ps = sigma ** 2 * 10 ** (snr / 10) * 2500.0 / (FS / 2)
    x = env * car * np.float32(math.sqrt(4 * ps))
    if fading == "deep_qsb":
        x = x * deep_qsb(r, len(x), float(r.uniform(10, 30)), float(r.uniform(2, 20)))
        return x
    return watterson(x, r, *FADING[fading])


def caller_offset(r: np.random.Generator) -> float:
    """Where a caller sits relative to our pitch: most call on frequency (70% within 30 Hz),
    hardly any farther than 100 Hz (the callers' own rigs and ears)."""
    if r.random() < 0.7:
        return float(r.uniform(-30, 30))
    return float(r.choice([-1.0, 1.0]) * r.uniform(30, 100))


def answered(snrs: list[float], offs: list[float]) -> int:
    """Whom we answer among several callers: the one most likely to be copied, the strongest."""
    return int(np.argmax(snrs))


def caller_offset_wide(r: np.random.Generator) -> float:
    """`caller_offset` widened (the `wide` CQ family): half pile onto our frequency, some call
    off it, a few far off (a rig on RIT, a different pitch)."""
    u = r.random()
    if u < 0.5:
        return float(r.uniform(-15, 15))
    s = float(r.choice([-1.0, 1.0]))
    return s * float(r.uniform(15, 60)) if u < 0.8 else s * float(r.uniform(60, 150))


# Whom we answer (`policy` of a CQ scene). How activators choose is not known, so the eval
# corpora are made with each of these: a rule of the front end that only works under one of
# them only matches the simulator. Caller 0 is the first to call.
CQ_POLICIES = ("strongest", "first", "closest", "random")


def answer_by(policy: str, r: np.random.Generator, snrs: list[float], offs: list[float]) -> int:
    if policy == "mix":
        policy = str(r.choice(CQ_POLICIES))
    if policy == "strongest":
        return int(np.argmax(snrs))
    if policy == "first":
        return 0
    if policy == "closest":
        return int(np.argmin(np.abs(offs)))
    if policy == "random":
        return int(r.integers(len(snrs)))
    raise ValueError(policy)


def make_cq_scene(r: np.random.Generator, cond: dict, dur: float = 120.0, pitch: float = 700.0) -> Scene:
    """We call CQ on one frequency and work whoever answers, as on a portable outing: while we
    send (CQ, the report, TU) the receiver is muted; after each of our transmissions, with the
    radio back on receive after its break-in delay, one to a few stations call 0.3-1.5 s later,
    mostly on our frequency and all within 100 Hz of it (`caller_offset`), the later ones a little
    after the first; we answer the strongest (`answered`), it gives its report, we send TU, and the next round starts with callers again
    or with a new CQ. The wanted transmissions (target) are the single caller's, or the
    one answered among several, and every report; the other callers are not (they are QRM).

    `cond["family"]` "wide" widens every guess above: up to 6 callers, half of them within 15
    Hz, some 60-150 Hz off; calls from 0.4 s before we are back on receive (their start lost)
    to 3 s after; levels +-10 dB; a call sent up to three times; tail-enders calling over the
    report; stations 120-400 Hz away working each other. `cond["policy"]` says whom we answer
    (`answer_by`; default the strongest). Without either the scene is as before."""
    wide = cond.get("family") == "wide"
    policy = str(cond.get("policy", "strongest"))
    n = int(dur * FS)
    sigma = 1.0
    me = synth.callsign(r)
    my_fist = draw_fist(r, "keyer", float(r.uniform(22, 30)))
    bk = float(r.uniform(0.1, 0.6))           # break-in delay: our last element to receive
    ours: list[tuple[float, float]] = []
    plan: list[tuple[float, list[str], Fist, float, float, bool, int]] = []   # start, words, fist, f0, snr, target, station
    n_st = 0

    def send(t: float, text: str) -> float:
        """Our transmission from t; returns when the radio is back on receive."""
        env, _ = keying(r, text.split(), my_fist)
        end = t + len(env) / FS + bk
        ours.append((t, end))
        return end

    t = float(r.uniform(0.5, 2.0))
    cq = True
    while t < dur - 8:
        if cq:
            t = send(t, str(r.choice([f"CQ CQ DE {me} {me} K", f"CQ {me} {me} K", f"CQ CQ CQ DE {me} {me} {me} K"])))
        k = int(r.choice([0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6] if wide else [0, 1, 1, 1, 1, 2, 2, 2, 3, 4]))
        if k == 0:                              # nobody: CQ again
            t += float(r.uniform(2.0, 4.0))
            cq = True
            continue
        spread = 10.0 if wide else 6.0
        snrs = [float(cond["snr"]) + float(r.uniform(-spread, spread)) for _ in range(k)]
        offs: list[float] = []
        while len(offs) < k:
            o = caller_offset_wide(r) if wide else caller_offset(r)
            if all(abs(o - p) >= (8 if wide else 15) for p in offs):
                offs.append(o)
        best = answered(snrs, offs) if policy == "strongest" else answer_by(policy, r, snrs, offs)
        # they answer our last element
        first = t - bk + float(r.uniform(-0.4, 3.0) if wide else r.uniform(0.3, 1.5))
        end = t
        calls = []
        for i in range(k):
            call = synth.callsign(r)
            kind = cond["keying"] if i == best else str(r.choice(["keyer"] * 4 + ["bug", "hand"]))
            fist = draw_fist(r, kind, float(r.uniform(*WPM[kind])) + (4 if kind == "keyer" else 0))
            u = r.random()
            if wide:
                text = (call if u < 0.78 else f"{call} {call}" if u < 0.88 else f"{call} {call} {call}" if u < 0.9
                        else f"DE {call}" if u < 0.98 else f"DE {call} {call}")
            else:
                # the call once, as POTA's CW guide and pileup etiquette have it; twice now and then
                text = call if u < 0.82 else f"{call} {call}" if u < 0.9 else f"DE {call}"
            t0 = first + (0.0 if i == 0 else float(r.uniform(0.0, 2.5 if wide else 1.2)))
            n_st += 1
            plan.append((t0, text.split(), fist, pitch + offs[i], snrs[i], i == best, n_st))
            env, _ = keying(r, text.split(), fist)
            end = max(end, t0 + len(env) / FS)
            calls.append((call, fist, pitch + offs[i], snrs[i], n_st))
        call, fist, f0, snr, st = calls[best]
        t = send(end + float(r.uniform(0.3, 1.0)), str(r.choice(
            [f"{call} 5NN", f"{call} 599 TU", f"{call} GM UR 599 599 BK", f"{call} TNX UR 599 BK"])))
        rep = str(r.choice(["TU 5NN", "R 599 TU", "BK TU UR 599 599 73 BK", "R R TNX 599 73 TU", f"R {call} 599 TU"]))
        t0 = t - bk + float(r.uniform(0.3, 1.2))
        plan.append((t0, rep.split(), fist, f0, snr, True, st))
        env, _ = keying(r, rep.split(), fist)
        if wide and k > 1 and r.random() < 0.3:
            # a tail-ender: one of the others calls again over the report's end
            c2, f2, o2, s2, st2 = calls[int(r.choice([i for i in range(k) if i != best]))]
            plan.append((t0 + len(env) / FS - float(r.uniform(0.0, 1.0)), [c2], f2, o2, s2, False, st2))
        t = send(t0 + len(env) / FS + float(r.uniform(0.3, 1.0)),
                 str(r.choice([f"TU {me}", "TU", f"TU QRZ? DE {me}", f"TU 73 {me} K"])))
        cq = r.random() < 0.4
    if wide:
        # stations working each other 120-400 Hz away (the rig's filter takes most of them off)
        for _ in range(int(r.choice([0, 1, 1, 2]))):
            f = pitch + float(r.choice([-1.0, 1.0]) * r.uniform(120, 400))
            snr = float(cond["snr"]) + float(r.uniform(-5, 10))
            fist = draw_fist(r, "keyer", float(r.uniform(*WPM["keyer"])))
            n_st += 1
            tt = float(r.uniform(0, 10))
            while tt < dur - 10:
                words = [synth.random_word(r) for _ in range(int(r.integers(3, 9)))]
                plan.append((tt, words, fist, f, snr, False, n_st))
                env, _ = keying(r, words, fist)
                tt += len(env) / FS + float(r.uniform(1, 8))
    # the scene ends in noise: transmissions that would run into the last 3 s are dropped
    rx = np.zeros(n, np.float32)
    txs: list[Tx] = []
    fading = cond["fading"]
    for t0, words, fist, f0, snr, target, st in plan:
        env, spans = keying(r, words, fist)
        i0 = int(round(t0 * FS))
        if i0 + len(env) > n - 3 * FS:
            continue
        rx[i0:i0 + len(env)] += _station_audio(r, env, f0, snr, fading, sigma)
        # the words we can hear: inside the scene, not cut by our muted receiver
        keep = [(w, t0 + s0, t0 + e0) for w, (s0, e0) in zip(words, spans)
                if t0 + s0 >= 0.3 and not any(a - 0.05 < t0 + e0 and t0 + s0 < b + 0.05 for a, b in ours)]
        if keep:
            txs.append(Tx(st, target, round(f0, 1), round(keep[0][1], 3), round(keep[-1][2], 3),
                          " ".join(w for w, _, _ in keep), round(fist.wpm, 1), fist.kind, round(snr, 1)))
    y, rig_info = _rig(r, rx, cond, pitch, sigma)
    # our transmissions: the receiver is muted (the radio's network audio is silence), 5 ms ramps
    gate = np.ones(n, np.float32)
    ramp = int(0.005 * FS)
    for a, b in ours:
        i0, i1 = int(a * FS), min(n, int(b * FS))
        if i0 >= n:
            continue
        gate[i0:i1] = 0.0
        gate[max(0, i0 - ramp):i0] = np.minimum(gate[max(0, i0 - ramp):i0], np.linspace(1, 0, i0 - max(0, i0 - ramp)))
        gate[i1:i1 + ramp] = np.minimum(gate[i1:i1 + ramp], np.linspace(0, 1, len(gate[i1:i1 + ramp])))
    y = y * gate
    clipped = float(np.mean(np.abs(y) >= 1.0))
    y = np.clip(y, -1.0, 1.0)
    agc_info = {k: v for k, v in rig_info.items() if k not in ("filter_centre", "knee_x_noise")}
    info = dict(cond, filter_centre=rig_info["filter_centre"], knee_x_noise=rig_info["knee_x_noise"],
                break_in_s=round(bk, 2), me=me, **agc_info)
    txs.sort(key=lambda x: x.t0)
    return Scene(y.astype(np.float32), pitch, info, txs, clipped, [(a, min(b, dur)) for a, b in ours if a < dur])


# ---------------------------------------------------------------------------- hard scenes

# The wanted station's speed in hard scenes: wider than WPM, a slow hand and a fast keyer
WPM_HARD = {"keyer": (14, 35), "hand": (10, 22), "bug": (18, 35)}
# no flutter (auroral, rare at mid latitudes; the sweep has it): it alone would decide the score
HARD_FADING = ["good", "moderate", "moderate", "poor", "deep_qsb"]


@dataclass
class Quirks:
    """What a transmitter does to its own signal."""
    drift_hz: float = 0.0     # over the scene (a VFO warming up)
    chirp_hz: float = 0.0     # frequency jump at key-down, decaying (a pulled oscillator)
    chirp_ms: float = 30.0
    hum: float = 0.0          # AM ripple depth from a poor supply
    hum_hz: float = 100.0


def draw_quirks(r: np.random.Generator, fist: Fist) -> Quirks:
    """Each at its own odds; clicks are a hard keying edge (fist.rise_ms)."""
    q = Quirks(drift_hz=float(r.uniform(-2, 2)))
    if r.random() < 0.3:
        fist.rise_ms = float(r.uniform(0.2, 1.0))
    if r.random() < 0.3:
        q.chirp_hz = float(r.uniform(10, 60)) * float(r.choice([-1.0, 1.0]))
        q.chirp_ms = float(r.uniform(10, 60))
    if r.random() < 0.3:
        q.drift_hz = float(r.uniform(-30, 30))
    if r.random() < 0.2:
        q.hum = float(r.uniform(0.1, 0.4))
        q.hum_hz = float(r.choice([100.0, 120.0]))
    return q


def _quirks(r: np.random.Generator, fist: Fist, on: bool) -> Quirks:
    """draw_quirks, or (with `on` false, for comparisons) the same draws thrown away."""
    rise = fist.rise_ms
    q = draw_quirks(r, fist)
    if on:
        return q
    fist.rise_ms = rise
    return Quirks(drift_hz=float(np.clip(q.drift_hz, -2, 2)))


def _keyed(r: np.random.Generator, env: np.ndarray, f0: float, snr: float, q: Quirks, sigma: float,
           shift: np.ndarray | None = None) -> np.ndarray:
    """A keyed carrier at `snr` (DeepCW's scale) with the transmitter's quirks; `shift` (Hz,
    per sample) moves it in the audio, as the receiver's dial does."""
    n = len(env)
    t = np.arange(n) / FS
    f = f0 + q.drift_hz * t / max(n / FS, 1e-9)
    if shift is not None:
        f = f + shift
    if q.chirp_hz:
        on = env > 0.5
        last = np.zeros(n, np.int64)
        rise = np.flatnonzero(on[1:] & ~on[:-1]) + 1
        last[rise] = rise
        since = (np.arange(n) - np.maximum.accumulate(last)) / FS
        f = f + q.chirp_hz * np.exp(-since / (q.chirp_ms * 1e-3)) * on
    ph = 2 * np.pi * np.cumsum(f) / FS + r.random() * 2 * np.pi
    ps = sigma ** 2 * 10 ** (snr / 10) * 2500.0 / (FS / 2)
    x = env * np.sin(ph).astype(np.float32) * np.float32(math.sqrt(4 * ps))
    if q.hum:
        x = x * ((1 - q.hum * (0.5 + 0.5 * np.sin(2 * np.pi * q.hum_hz * t))) / (1 - q.hum / 2)).astype(np.float32)
    return x.astype(np.float32)


def _path(r: np.random.Generator, x: np.ndarray, fading: str) -> np.ndarray:
    if fading == "deep_qsb":
        return x * deep_qsb(r, len(x), float(r.uniform(10, 30)), float(r.uniform(2, 20)))
    return watterson(x, r, *FADING[fading])


def hard_conditions(r: np.random.Generator) -> dict:
    """A crowded band with bad conditions together, not one at a time: the wanted station at
    -8..+10 dB through fading, mostly by hand or bug, 2-4 other stations (some inside the
    filter, one perhaps near zero beat), often its QSO partner close by, tune-up carriers,
    and transmitters with clicks, chirp, drift or hum."""
    kind = str(r.choice(["keyer", "hand", "hand", "bug", "bug"]))
    return dict(snr=float(r.uniform(-8, 10)), agc=str(r.choice(FACTORS["agc"])), fading=str(r.choice(HARD_FADING)),
                keying=kind, noise=str(r.choice(["flat", "steps", "qrn"])), qrm="crowd",
                filter=int(r.choice([500, 1000])), start=str(r.choice(["clean", "mid"])),
                detune=int(r.choice([0, 0, 10, 20, 30])), crowd=int(r.integers(2, 5)),
                partner=bool(r.random() < 0.6), carriers=int(r.choice([0, 1, 1, 2])), quirks=True)


def qso_conditions(r: np.random.Generator) -> dict:
    """An S3 QSO as the activator hears it: one chaser (target) taking turns with us (our overs
    mute the receiver), every factor drawn together at moderate odds: -10..+20 dB, keyer, bug or
    hand at WPM_HARD speeds, fading, noise and AGC of any kind, 0-2 stations nearby, a tune-up
    carrier now and then, transmitter quirks. For model comparisons: many scenes, scored per
    transmission, split by factor (scripts/compare_models.py)."""
    kind = str(r.choice(["keyer", "keyer", "keyer", "bug", "hand"]))
    return dict(family="qso", snr=float(r.uniform(-10, 20)), agc=str(r.choice(["fast", "fast", "mid", "slow"])),
                fading=str(r.choice(["none", "good", "moderate", "poor", "deep_qsb"])), keying=kind,
                noise=str(r.choice(["flat", "flat", "steps", "qrn"])), qrm="crowd", filter=500, start="clean",
                detune=int(r.choice([0, 0, 10, 20])), crowd=int(r.choice([0, 0, 1, 2])), partner=False,
                carriers=int(r.choice([0, 0, 0, 1])), quirks=True)


def make_hard_scene(r: np.random.Generator, cond: dict, dur: float = 90.0, pitch: float = 700.0) -> Scene:
    """The wanted station (target) and, with `partner`, the other side of its QSO a few Hz off
    (also target: both are in the channel, and the decoder should read them as an operator
    would), taking turns; `crowd` other stations with their own QSOs at their own offsets
    (not target): near zero beat (8-25 Hz, 8-15 dB weaker), close (25-100 Hz, -10..+10 dB) or
    in the passband (100-400 Hz, -6..+15 dB), all from the wanted station, the last two
    farther from the pitch than it by 25 Hz (the operator tuned the station they want; detune
    stays within 30 Hz here, the sweep covers more); `carriers` tune-ups of 2-10 s, and perhaps a
    weak steady birdie. Every transmitter has its quirks (Quirks)."""
    n = int(dur * FS)
    sigma = 1.0
    txs: list[Tx] = []
    rx = np.zeros(n, np.float32)
    det = float(cond.get("detune", 0)) * float(r.choice([-1.0, 1.0]))
    kind = cond["keying"]
    fist = draw_fist(r, kind, float(r.uniform(*WPM_HARD[kind])))
    want = _Station(0, synth.callsign(r), pitch + det + float(r.normal(0, 8)), float(cond["snr"]), fist,
                    (0.0, 0.0), True)
    quirk = bool(cond.get("quirks", True))
    quirks = {0: _quirks(r, fist, quirk)}
    fading = {0: cond["fading"]}
    stations = [want]
    other = synth.callsign(r)
    if cond.get("partner"):
        k2 = str(r.choice(["keyer", "keyer", "hand", "bug"]))
        f2 = draw_fist(r, k2, float(r.uniform(*WPM_HARD[k2])))
        stations.append(_Station(1, other, want.f0 + float(np.clip(r.normal(0, 15), -40, 40)),
                                 max(want.snr + float(r.uniform(-8, 8)), -12.0), f2, (0.0, 0.0), True))
        quirks[1] = _quirks(r, f2, quirk)
        fading[1] = str(r.choice(["good", "moderate", "poor", "deep_qsb"]))
    tracks = {st.idx: np.zeros(n, np.float32) for st in stations}
    # the QSO: overs in turn (with a partner, 0.5-2.5 s apart; alone, 2-15 s for the unheard side)
    t: float | None = None if cond["start"] == "mid" else float(r.uniform(0.5, 3.0))
    turn, first = 0, True
    s3 = cond.get("family") == "qso"      # we are the other side: our overs fill the gaps, receiver muted
    ours: list[tuple[float, float]] = []
    while t is None or t < dur - 4:
        st = stations[turn]
        if s3:
            t, length = _lay_over(r, tracks[st.idx], txs, st, other, first, t, dur, s3_over_text, 2.0)
        else:
            t, length = _lay_over(r, tracks[st.idx], txs, st, want.call if st.idx else other, first, t, dur)
        first = False
        if len(stations) > 1:
            t += length + float(r.uniform(0.5, 2.5))
            turn = 1 - turn
        elif s3:
            gap = float(r.uniform(3, 15))
            a = t + length + float(r.uniform(0.3, 1.0))       # we answer, then they after our break-in
            b = t + length + gap - float(r.uniform(0.3, 1.0))
            if b - a > 1.0:
                ours.append((a, b))
            t += length + gap
        else:
            t += length + float(r.uniform(2, 15))
    # the crowd: their own QSOs, each one side heard
    # (offsets from the wanted station, at least 8 Hz from it and from its partner)
    qso = [s.f0 for s in stations]
    for j in range(int(cond.get("crowd", 0))):
        u = r.random()
        for _ in range(20):
            if u < 0.2:
                off, rel = float(r.uniform(8, 25)), float(r.uniform(-15, -8))
            elif u < 0.6:
                off, rel = float(r.uniform(25, 100)), float(r.uniform(-10, 10))
            else:
                off, rel = float(r.uniform(100, 400)), float(r.uniform(-6, 15))
            fj0 = want.f0 + off * float(r.choice([-1.0, 1.0]))
            # a station as strong as the wanted one is farther from the pitch than it, or the
            # operator would have tuned that one (only a much weaker one sits closer)
            near_ok = u < 0.2 or abs(fj0 - pitch) >= abs(want.f0 - pitch) + 25
            if near_ok and all(abs(fj0 - f) >= 8 for f in qso):
                break
        kj = str(r.choice(["keyer", "keyer", "keyer", "hand", "bug"]))
        fj = draw_fist(r, kj, float(r.uniform(*WPM_HARD[kj])))
        st = _Station(10 + j, synth.callsign(r), fj0, want.snr + rel, fj, (0.0, 0.0), False)
        quirks[st.idx] = _quirks(r, fj, quirk)
        fading[st.idx] = str(r.choice(["none", "good", "moderate", "poor", "deep_qsb"]))
        tracks[st.idx] = np.zeros(n, np.float32)
        stations.append(st)
        tj, oj = float(r.uniform(0.0, 20.0)), synth.callsign(r)
        while tj < dur - 4:
            tj, length = _lay_over(r, tracks[st.idx], txs, st, oj, tj == 0.0, tj, dur)
            tj += length + float(r.uniform(2, 15))
    for st in stations:
        rx += _path(r, _keyed(r, tracks[st.idx], st.f0, st.snr, quirks[st.idx], sigma), fading[st.idx])
    # carriers: tune-ups (2-10 s, strong) and perhaps a weak birdie all through
    carriers = []
    ramp = np.hanning(int(0.01 * FS) * 2 + 1)[: int(0.01 * FS)].astype(np.float32)
    for _ in range(int(cond.get("carriers", 0))):
        a = int(r.uniform(0, dur - 12) * FS)
        b = a + int(r.uniform(2, 10) * FS)
        env = np.zeros(n, np.float32)
        env[a:b] = 1.0
        env[a:a + len(ramp)] = ramp
        env[b - len(ramp):b] = ramp[::-1]
        f, snr = pitch + float(r.uniform(-350, 350)), float(r.uniform(-5, 20))
        rx += _keyed(r, env, f, snr, Quirks(), sigma)
        carriers.append(dict(f=round(f, 1), t0=round(a / FS, 2), t1=round(b / FS, 2), snr=round(snr, 1)))
    if r.random() < 0.3:
        f, snr = pitch + float(r.uniform(40, 300)) * float(r.choice([-1.0, 1.0])), float(r.uniform(-15, -5))
        rx += _keyed(r, np.ones(n, np.float32), f, snr, Quirks(), sigma)
        carriers.append(dict(f=round(f, 1), t0=0.0, t1=dur, snr=round(snr, 1)))
    y, rig_info = _rig(r, rx, cond, pitch, sigma)
    clipped = float(np.mean(np.abs(y) >= 1.0))
    y = np.clip(y, -1.0, 1.0)
    st_info = [dict(idx=st.idx, call=st.call, f0=round(st.f0, 1), snr=round(st.snr, 1), target=st.target,
                    keying=st.fist.kind, wpm=round(st.fist.wpm, 1), fading=fading[st.idx],
                    **{k: round(v, 2) for k, v in asdict(quirks[st.idx]).items()},
                    clicks=st.fist.rise_ms < 1.5) for st in stations]
    if ours:
        gate = np.ones(n, np.float32)
        ramp = int(0.005 * FS)
        for a, b in ours:
            i0, i1 = int(a * FS), min(n, int(b * FS))
            if i0 >= n:
                continue
            gate[i0:i1] = 0.0
            gate[max(0, i0 - ramp):i0] = np.linspace(1, 0, i0 - max(0, i0 - ramp))
            gate[i1:i1 + ramp] = np.linspace(0, 1, len(gate[i1:i1 + ramp]))
        y = y * gate
        txs = [x for x in txs if not any(a - 0.05 < x.t1 and x.t0 < b + 0.05 for a, b in ours)]
    info = dict(cond, stations=st_info, carrier_list=carriers, **rig_info)
    txs.sort(key=lambda x: x.t0)
    return Scene(y.astype(np.float32), pitch, info, txs, clipped, [(a, min(b, dur)) for a, b in ours if a < dur])


# ---------------------------------------------------------------------------- tuning scenes

def tune_conditions(r: np.random.Generator) -> dict:
    """A band with a few QSOs in it and an operator going from one to another with the dial:
    moderate conditions (the dial is what is tested), AGC, filter and noise at random."""
    return dict(snr=float(r.uniform(-3, 12)), agc=str(r.choice(FACTORS["agc"])),
                fading=str(r.choice(["none", "good", "moderate", "poor", "deep_qsb"])),
                keying=str(r.choice(["keyer", "keyer", "hand", "bug"])), noise=str(r.choice(["flat", "steps", "qrn"])),
                qrm="band", filter=int(r.choice([500, 1000])), start="tuned", detune=25,
                stations=int(r.integers(4, 7)), quirks=True)


def make_tune_scene(r: np.random.Generator, cond: dict, dur: float = 120.0, pitch: float = 700.0) -> Scene:
    """`stations` stations, each one side of its own QSO, 150-1500 Hz apart across 3 kHz of band.
    The operator starts on one (within `detune` Hz of the pitch, the dial in 10 Hz steps),
    listens 12-35 s, then turns the dial to another: 0.4-2 s of turning (the dial read every
    100 ms), landing within `detune` Hz, and one time in three a small correction 0.5-1.5 s
    later. The target is the station tuned in: its words from 0.5 s after the dial stops to
    when it moves again. A station's frequency in the audio is pitch + (its frequency - dial)."""
    n = int(dur * FS)
    sigma = 1.0
    fs_rf: list[float] = []
    while len(fs_rf) < int(cond["stations"]):
        f = float(r.uniform(-1500, 1500))
        if all(abs(f - g) >= 150 for g in fs_rf):
            fs_rf.append(f)
    stations, quirks, fading = [], {}, {}
    for i, f in enumerate(fs_rf):
        kind = cond["keying"] if i == 0 else str(r.choice(["keyer", "keyer", "hand", "bug"]))
        fist = draw_fist(r, kind, float(r.uniform(*WPM_HARD[kind])))
        stations.append(_Station(i, synth.callsign(r), f, float(cond["snr"]) + (0.0 if i == 0 else float(r.uniform(-6, 6))),
                                 fist, (0.0, 0.0), True))
        quirks[i] = _quirks(r, fist, bool(cond.get("quirks", True)))
        fading[i] = cond["fading"] if i == 0 else str(r.choice(["none", "good", "moderate", "poor", "deep_qsb"]))
    # the operator: dial (offset Hz) at each 0.1 s step, and the tuned periods
    det = float(cond.get("detune", 25))
    step = int(0.1 * FS)
    dial = np.zeros(n // step + 2)
    def land(f: float) -> float:
        return float(np.round((f + r.uniform(-det, det)) / 10.0) * 10.0)
    cur = int(r.integers(len(stations)))
    pos = land(fs_rf[cur])
    tuned: list[tuple[int, float, float]] = []     # station, from s, to s
    t, t_from = 0.0, 0.3
    while True:
        t_move = t + float(r.uniform(12, 35))
        dial[int(t * 10):] = pos
        if t_move >= dur - 3:
            tuned.append((cur, t_from, dur))
            break
        tuned.append((cur, t_from, t_move))
        nxt = int(r.choice([i for i in range(len(stations)) if i != cur]))
        goal = land(fs_rf[nxt])
        k = max(int(r.uniform(0.4, 2.0) * 10), 2)
        for j in range(1, k + 1):
            u = j / k
            dial[int(t_move * 10) + j:] = float(np.round((pos + (goal - pos) * (3 * u * u - 2 * u ** 3)) / 10.0) * 10.0)
        t_end = t_move + k / 10
        pos = goal
        if r.random() < 1 / 3:                       # a small correction
            t_fix = t_end + float(r.uniform(0.5, 1.5))
            pos = land(fs_rf[nxt])
            dial[int(t_fix * 10):] = pos
            t_end = t_fix
        cur, t, t_from = nxt, t_end, t_end + 0.5
    shift = -np.repeat(dial, step)[:n]               # in 0.1 s steps, as the dial moves
    rx = np.zeros(n, np.float32)
    txs: list[Tx] = []
    for st in stations:
        sig = np.zeros(n, np.float32)
        other = synth.callsign(r)
        tj, first = float(r.uniform(-8.0, 3.0)), True
        while tj < dur - 4:
            words = over_text(r, st.call, other, first).split()
            env, spans = keying(r, words, st.fist)
            i0 = int(round(tj * FS))
            a, b = max(0, i0), min(n - 3 * FS, i0 + len(env))
            if b > a:
                sig[a:b] = env[a - i0:b - i0]
                for k, a0, a1 in tuned:
                    if k != st.idx:
                        continue
                    keep = [(w, tj + s0, tj + e0) for w, (s0, e0) in zip(words, spans)
                            if tj + s0 >= a0 and tj + e0 <= a1 and tj + e0 <= dur - 3.3]
                    if keep:
                        txs.append(Tx(st.idx, True, round(pitch + st.f0, 1), round(keep[0][1], 3), round(keep[-1][2], 3),
                                      " ".join(w for w, _, _ in keep), round(st.fist.wpm, 1), st.fist.kind, round(st.snr, 1)))
            first = False
            tj += len(env) / FS + float(r.uniform(2, 8))
        fa = pitch + st.f0 + shift                    # its frequency in the audio
        x = _keyed(r, sig, pitch + st.f0, st.snr, quirks[st.idx], sigma, shift)
        x = x * ((fa > 60) & (fa < FS / 2 - 60)).astype(np.float32)   # far off: not heard at all
        rx += _path(r, x, fading[st.idx])
    y, rig_info = _rig(r, rx, cond, pitch, sigma)
    clipped = float(np.mean(np.abs(y) >= 1.0))
    y = np.clip(y, -1.0, 1.0)
    st_info = [dict(idx=st.idx, call=st.call, f_rf=round(st.f0, 1), snr=round(st.snr, 1), keying=st.fist.kind,
                    wpm=round(st.fist.wpm, 1), fading=fading[st.idx]) for st in stations]
    info = dict(cond, station_list=st_info, tuned=[[k, round(a, 2), round(b, 2)] for k, a, b in tuned], **rig_info)
    steps = [(0.0, float(dial[0]))] + [(i / 10.0, float(dial[i])) for i in range(1, len(dial)) if dial[i] != dial[i - 1] and i / 10.0 < dur]
    txs.sort(key=lambda x: x.t0)
    return Scene(y.astype(np.float32), pitch, info, txs, clipped, dial=steps)
