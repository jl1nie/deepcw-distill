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

    def manifest(self) -> dict:
        m = {"pitch": self.pitch, "cond": self.cond, "clipped": self.clipped,
             "txs": [asdict(t) for t in self.txs]}
        if self.ours:
            m["tx"] = [[round(a, 3), round(b, 3)] for a, b in self.ours]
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
            words = over_text(r, st.call, other, first).split()
            env, spans = keying(r, words, st.fist)
            while len(env) / FS < 8.0:                 # short overs get another line
                words += over_text(r, st.call, other, False).split()
                env, spans = keying(r, words, st.fist)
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
            first = False
            t_start += len(env) / FS + float(r.uniform(2, 15))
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
    noise = r.standard_normal(n).astype(np.float32) * sigma
    if cond["noise"] == "steps":
        noise *= noise_steps(r, n)
    rx += noise
    if cond["noise"] == "qrn":
        rx += qrn(r, n, sigma)
    # the rig: CW filter (a little off centre, as passband tuning leaves it), then AGC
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
    clipped = float(np.mean(np.abs(y) >= 1.0))
    y = np.clip(y, -1.0, 1.0)
    info = dict(cond, filter_centre=round(fc, 1), knee_x_noise=round(knee / noise_rms, 2), **agc_info)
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


def make_cq_scene(r: np.random.Generator, cond: dict, dur: float = 120.0, pitch: float = 700.0) -> Scene:
    """We call CQ on one frequency and work whoever answers, as on a portable outing: while we
    send (CQ, the report, TU) the receiver is muted; after each of our transmissions, with the
    radio back on receive after its break-in delay, one to a few stations call 0.3-1.5 s later,
    each up to 200 Hz off our pitch, the later ones a little after the first; we answer the
    strongest, it gives its report, we send TU, and the next round starts with callers again
    or with a new CQ. The wanted transmissions (target) are the single caller's, or the
    strongest of several, and every report; the other callers are not (they are QRM)."""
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
        k = int(r.choice([0, 1, 1, 1, 1, 2, 2, 2, 3, 4]))
        if k == 0:                              # nobody: CQ again
            t += float(r.uniform(2.0, 4.0))
            cq = True
            continue
        snrs = [float(cond["snr"]) + float(r.uniform(-6, 6)) for _ in range(k)]
        best = int(np.argmax(snrs))
        offs: list[float] = []
        while len(offs) < k:
            o = float(r.uniform(-200, 200))
            if all(abs(o - p) >= 20 for p in offs):
                offs.append(o)
        first = t - bk + float(r.uniform(0.3, 1.5))   # they answer our last element
        end = t
        calls = []
        for i in range(k):
            call = synth.callsign(r)
            kind = cond["keying"] if i == best else str(r.choice(["keyer"] * 4 + ["bug", "hand"]))
            fist = draw_fist(r, kind, float(r.uniform(*WPM[kind])) + (4 if kind == "keyer" else 0))
            u = r.random()
            text = call if u < 0.55 else f"{call} {call}" if u < 0.9 else f"DE {call}"
            t0 = first + (0.0 if i == 0 else float(r.uniform(0.0, 1.2)))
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
        t = send(t0 + len(env) / FS + float(r.uniform(0.3, 1.0)),
                 str(r.choice([f"TU {me}", "TU", f"TU QRZ? DE {me}", f"TU 73 {me} K"])))
        cq = r.random() < 0.4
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
    noise = r.standard_normal(n).astype(np.float32) * sigma
    if cond["noise"] == "steps":
        noise *= noise_steps(r, n)
    rx += noise
    if cond["noise"] == "qrn":
        rx += qrn(r, n, sigma)
    bw = float(cond["filter"])
    fc = pitch + float(r.uniform(-30, 30))
    y = fft_filter(rx, rig_filter(fc, bw))
    noise_rms = sigma * math.sqrt(bw / (FS / 2))
    knee = noise_rms * float(r.uniform(2.0, 5.0))
    y, agc_info = agc(y, r, cond["agc"], knee)
    ref = knee if cond["agc"] != "off" else noise_rms * 3.5
    y = y * np.float32(0.25 / ref)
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
    info = dict(cond, filter_centre=round(fc, 1), knee_x_noise=round(knee / noise_rms, 2), break_in_s=round(bk, 2),
                me=me, **agc_info)
    txs.sort(key=lambda x: x.t0)
    return Scene(y.astype(np.float32), pitch, info, txs, clipped, [(a, min(b, dur)) for a, b in ours if a < dur])
