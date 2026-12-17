"""Synthetic CW clips with label text.

SNR follows the DeepCW README: time-averaged signal power over the whole clip
(about 50% keying duty) against noise power in a 2500 Hz bandwidth.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np

FS = 3200

MORSE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.", "G": "--.", "H": "....",
    "I": "..", "J": ".---", "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---", "P": ".--.",
    "Q": "--.-", "R": ".-.", "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
    "Y": "-.--", "Z": "--..", "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.", "/": "-..-.", "?": "..--..",
    ".": ".-.-.-", ",": "--..--",
}
CHARS = [",", ".", "/", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "?"] + [chr(c) for c in range(65, 91)] + [" "]
CHAR_TO_ID = {c: i for i, c in enumerate(CHARS)}
BLANK = 41

WORDS = (
    "CQ DE TEST UR RST 599 5NN TU 73 88 GM GA GE NAME OP QTH RIG ANT WX HR ES FB BK K KN AGN PSE TNX QSL "
    "QRZ QRL QRM QRN QSB QSO QSY QRP QRO SOTA POTA IOTA JCC JCG WKD CFM DR OM YL HW CPY SRI NR FER AR SK UP"
).split()
PREFIXES = "JA JH JR JE JF JG JI JJ JK JL JM JN JO JP JQ JS 7K 7L 8J K W N AA KH6 VE DL G F I EA OH SM UA BY BV HL VK ZL PY LU".split()
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


_CALL_POOL: list[str] | None = None


def load_callsigns(path: str) -> list[str]:
    """JTDX's ALLCALL7.TXT (one 'CALL,' per line, '//' comments): real callsigns seen on the air.
    Not vendored; mfsk-core points the same JTDX_ALLCALL7 variable at it."""
    calls = []
    for line in open(path, encoding="ascii", errors="ignore"):
        c = line.strip().rstrip(",").upper()
        if c and not c.startswith("//") and all(ch in MORSE for ch in c):
            calls.append(c)
    return calls


def set_callsign_pool(calls: list[str] | None) -> None:
    global _CALL_POOL
    _CALL_POOL = calls or None


if os.environ.get("JTDX_ALLCALL7"):
    set_callsign_pool(load_callsigns(os.environ["JTDX_ALLCALL7"]))


def callsign(r: np.random.Generator) -> str:
    """A callsign: from the real-callsign pool if one is loaded (90 %), else made up."""
    if _CALL_POOL and r.random() < 0.9:
        return _CALL_POOL[int(r.integers(0, len(_CALL_POOL)))]
    cs = r.choice(PREFIXES) + str(r.integers(0, 10)) + "".join(r.choice(list(LETTERS), r.integers(1, 4)))
    if r.random() < 0.08:
        cs += "/" + r.choice(["P", "M", "QRP", str(r.integers(0, 10))])
    return cs


def random_word(r: np.random.Generator) -> str:
    u = r.random()
    if u < 0.35:
        return callsign(r)
    if u < 0.70:
        return r.choice(WORDS)
    if u < 0.82:
        num = "".join(r.choice(list("0123456789"), r.integers(1, 5)))
        if r.random() < 0.15:          # cut numbers: T = 0, N = 9 (now and then A = 1)
            num = num.replace("0", "T").replace("9", "N").replace("1", "A" if r.random() < 0.3 else "1")
        return num
    pool = list(MORSE.keys())
    return "".join(r.choice(pool, r.integers(1, 7)))


@dataclass
class KeyingParams:
    wpm: float
    dah_ratio: float = 3.0
    jitter: float = 0.0        # std of element length, fraction of dit
    char_stretch: float = 1.0  # Farnsworth-like spacing stretch
    word_stretch: float = 1.0
    word_jitter: float = 0.0   # std of each word gap, fraction (word gaps are timed by hand)
    spans: list = field(default_factory=list)   # set by keying_envelope: (start_s, end_s) of run-together prosigns
    rise_ms: float = 5.0


# Prosigns are always keyed run-together on the air (no letter gap): <BK> = -...-.- , etc.
# The vocabulary has no prosign symbols, so the label stays the two letters, as the teacher
# writes them. Probability that an occurrence of the word is sent run-together.
RUN_TOGETHER = {"BK": 1.0, "KN": 1.0, "AR": 1.0, "SK": 1.0}


def short_word_gaps(r: np.random.Generator, kp: KeyingParams) -> None:
    """On the air the word space is timed by hand even with a keyer: usually somewhat shorter
    than the textbook 7 dits (4-6 is common), and it wanders a little from gap to gap."""
    if r.random() < 0.7:
        kp.word_stretch = float(r.uniform(0.6, 1.0))
    kp.word_jitter = float(r.uniform(0.03, 0.15))


def keying_envelope(r: np.random.Generator, words: list[str], kp: KeyingParams) -> tuple[np.ndarray, list[int]]:
    """Return a 0/1-ish envelope and the sample index where each word ends."""
    # Built a word at a time: the jitter of a word's elements is drawn in one call (the same
    # numbers, in the same order, as one draw per element), and the envelope is one np.repeat.
    dit = 1.2 / kp.wpm
    levels: list[np.ndarray] = []
    durs: list[np.ndarray] = []
    word_end_t: list[float] = []
    t = 0.0
    kp.spans = []
    for wi, w in enumerate(words):
        lv: list[float] = []
        base: list[float] = []
        gap = None
        if wi:
            g = 7 * dit * kp.word_stretch * max(0.5, 1.0 + kp.word_jitter * r.standard_normal())
            gap = max(g * (1.0 + kp.jitter * r.standard_normal()), 0.3 * dit)
            t += gap
        codes = [MORSE[c] for c in w]
        t_word = t
        run_together = w in RUN_TOGETHER and r.random() < RUN_TOGETHER[w]
        if run_together:
            codes = ["".join(codes)]
        for ci, code in enumerate(codes):
            if ci:
                lv.append(0.0)
                base.append(3 * dit * kp.char_stretch)
            for si, s in enumerate(code):
                if si:
                    lv.append(0.0)
                    base.append(dit)
                lv.append(1.0)
                base.append(dit if s == "." else kp.dah_ratio * dit)
        d = np.maximum(np.array(base) * (1.0 + kp.jitter * r.standard_normal(len(base))), 0.3 * dit)
        for v in d.tolist():   # summed one by one, as before (np.sum rounds differently)
            t += v
        if gap is not None:
            lv.insert(0, 0.0)
            d = np.concatenate([[gap], d])
        levels.append(np.array(lv, np.float32))
        durs.append(d)
        if run_together:
            kp.spans.append([t_word, t])
        word_end_t.append(t)
    if levels:
        n = np.array([int(round(v * FS)) for v in np.concatenate(durs).tolist()])
        env = np.repeat(np.concatenate(levels), n)
    else:
        env = np.zeros(0, np.float32)
    rise = max(1, int(kp.rise_ms * 1e-3 * FS))
    k = np.hanning(2 * rise + 1).astype(np.float32)
    k /= k.sum()
    env = np.convolve(env, k, mode="same").astype(np.float32)
    return env, [int(round(x * FS)) for x in word_end_t]


def tone(n: int, f0: float, drift_hz: float, r: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / FS
    f = f0 + drift_hz * (t / max(t[-1], 1e-6) if n > 1 else 0)
    phase = 2 * np.pi * np.cumsum(f) / FS + r.random() * 2 * np.pi
    return np.sin(phase).astype(np.float32)


def qsb(n: int, r: np.random.Generator, depth: float) -> np.ndarray:
    if depth <= 0:
        return np.ones(n, np.float32)
    t = np.arange(n) / FS
    period = r.uniform(1.5, 10.0)
    g = 1.0 - depth * 0.5 * (1 + np.sin(2 * np.pi * t / period + r.random() * 6.28))
    return g.astype(np.float32)


def noise_for_snr(r: np.random.Generator, signal: np.ndarray, snr_db: float) -> np.ndarray:
    ps = float(np.mean(signal ** 2)) if signal.size else 1e-6
    sigma2 = ps / 10 ** (snr_db / 10) * (FS / 2) / 2500.0
    return r.normal(0.0, math.sqrt(max(sigma2, 1e-12)), signal.shape).astype(np.float32)


def qrn(r: np.random.Generator, n: int, level: float) -> np.ndarray:
    out = np.zeros(n, np.float32)
    for _ in range(r.poisson(n / FS * r.uniform(0.2, 3.0))):
        i = r.integers(0, n)
        L = int(r.integers(5, 80))
        burst = r.standard_normal(L).astype(np.float32) * np.exp(-np.arange(L) / (L / 4)).astype(np.float32)
        out[i:i + L] += level * r.uniform(2, 15) * burst[: n - i]
    return out


@dataclass
class Clip:
    audio: np.ndarray
    text: str
    snr_db: float
    wpm: float
    # (start_s, end_s) of labelled run-together prosigns: the teacher misreads about a third of
    # them, so train.py drops the KL term there and lets CTC alone teach them
    kd_skip: list = field(default_factory=list)
    f0: float = 700.0          # tone pitch (Hz), for channel views


# Farnsworth spacing in augmented clips. Stretched letter gaps make a normal 7-dit word gap
# ambiguous until the decoder has heard enough of a sender to know his spacing; a causal
# (streaming) student pays for that at the start of a transmission ("H OH8O" -> "HOH8O").
FARNSWORTH_P = 0.2
# share of augmented clips that start mid-transmission (train.py --mid-start)
MID_START_P = 0.0
FARNSWORTH_MAX = 2.5


def make_clip(
    r: np.random.Generator,
    duration: float = 12.0,
    snr_db: float | None = None,
    wpm: float | None = None,
    augment: bool = False,
    empty_prob: float = 0.0,
    words: list[str] | None = None,
) -> Clip:
    n = int(duration * FS)
    if snr_db is None:
        # Bias towards the weak-signal region where distillation matters most, but keep
        # strong and noise-free signals: without them students fail above ~20 dB.
        snr_db = float(r.choice([r.uniform(-18, -6), r.uniform(-6, 10), r.uniform(10, 40), 99.0],
                                p=[0.6, 0.3, 0.08, 0.02]))
    if wpm is None:
        wpm = float(r.uniform(12, 40) if augment else r.choice([15, 20, 25, 30]))
    kp = KeyingParams(wpm=wpm)
    f0 = float(r.uniform(550, 1050))
    drift = 0.0
    if augment:
        kp.dah_ratio = float(r.uniform(2.6, 3.6)) if r.random() < 0.5 else 3.0
        kp.jitter = float(r.uniform(0.0, 0.15)) if r.random() < 0.5 else 0.0
        if r.random() < FARNSWORTH_P:
            kp.char_stretch = float(r.uniform(1.0, FARNSWORTH_MAX))
            kp.word_stretch = kp.char_stretch
        else:
            short_word_gaps(r, kp)
        kp.rise_ms = float(r.uniform(2, 8))
        f0 = float(r.uniform(450, 1150))
        drift = float(r.uniform(-10, 10)) if r.random() < 0.3 else 0.0

    if empty_prob and r.random() < empty_prob:
        sig = np.zeros(n, np.float32)
        ref = 0.1 * tone(n, f0, 0, r)  # reference power for the noise level
        audio = noise_for_snr(r, ref * 0.7, snr_db)
        return Clip(_normalise(audio), "", snr_db, wpm, f0=f0)

    # Build words until the clip is full, then drop the ones that overflow.
    lead = int(r.uniform(0.2, 1.5) * FS)
    # A share of clips joins a transmission already under way (0.3-4 s in): a streaming
    # decoder started, reset or retuned mid-transmission sees just that, and a model taught
    # only clips that open with noise reads nothing there. The word cut by the start is not
    # in the label (the teacher, seeing both sides of it, may still read its tail).
    if augment and words is None and MID_START_P > 0 and r.random() < MID_START_P:
        lead = -int(r.uniform(0.3, 4.0) * FS)
    if words is None:
        words = []
        while True:
            words.append(random_word(r))
            env, ends = keying_envelope(r, words, kp)
            if lead + len(env) > n - int(0.3 * FS) or len(words) > 40:
                break
    else:
        words = list(words)
    env, ends = keying_envelope(r, words, kp)
    keep = [i for i, e in enumerate(ends) if lead + e <= n - int(0.3 * FS)]
    # the first word wholly inside the clip (it starts after the previous one's end)
    first = 0 if lead >= 0 else next((i for i in range(1, len(ends)) if lead + ends[i - 1] >= 0), len(ends))
    if not keep:
        words, env = [], np.zeros(0, np.float32)
    else:
        last = keep[-1]
        words = words[first: last + 1]
        env = env[: ends[last] + int(0.01 * FS)]

    full_env = np.zeros(n, np.float32)
    if lead >= 0:
        full_env[lead: lead + len(env)] = env[: n - lead]
    else:
        part = env[-lead: -lead + n]
        full_env[: len(part)] = part
    sig = full_env * tone(n, f0, drift, r)
    if augment and r.random() < 0.3:
        sig *= qsb(n, r, float(r.uniform(0.3, 0.9)))
    noise = noise_for_snr(r, sig, snr_db)
    audio = sig + noise
    if augment and r.random() < 0.15:
        audio += qrn(r, n, float(np.std(noise)))
    if augment and r.random() < 0.15:
        # Weaker interfering CW (>= 6 dB down) at another pitch; not labelled.
        kq = KeyingParams(wpm=float(r.uniform(12, 35)))
        qenv, _ = keying_envelope(r, [random_word(r) for _ in range(8)], kq)
        qenv = np.resize(qenv, n)
        foff = f0 + float(r.choice([-1, 1]) * r.uniform(80, 300))
        foff = float(np.clip(foff, 420, 1180))
        audio += 10 ** (-r.uniform(6, 15) / 20) * qenv * tone(n, foff, 0, r)
    t_lead, t_max = lead / FS, n / FS - 0.3
    skip = [(t_lead + s, t_lead + e) for s, e in kp.spans if t_lead + e <= t_max and t_lead + s >= 0]
    return Clip(_normalise(audio), " ".join(words), snr_db, wpm, skip, f0=f0)


def make_long_clip(r: np.random.Generator, duration: float = 36.0, carrier_p: float = 0.0,
                   fading_p: float = 0.0, flutter_p: float = 0.0, repeat_p: float = 0.0) -> Clip:
    """A long stretch of one receiver channel: short transmissions (1-6 words, each its own
    station, keying and level, all within +/-10 Hz of the channel pitch) separated by 1-15 s
    of noise, after a noise-only lead of up to 15 s.

    A streaming student runs on a channel for ever, and its output depends on the last ~30 s
    (6 layers x 4.8 s of attention). Clips of <= 12 s starting with a signal never show it
    "seconds of noise, then a station", after which it decoded nothing; these do.

    `carrier_p`: the chance that a stretch of noise of 3 s or more holds an unkeyed carrier
    (a tune-up, 1-20 s, -5 to +20 dB, half of them within 40 Hz of the channel pitch). It is
    labelled as nothing: no training data had a carrier, and every model read some as '0'
    (docs/en/model_family_plan.md, viewpoint 4). Drawn after the transmissions, so clips with
    carrier_p 0 are as before.

    `fading_p`: the chance that a transmission comes through Watterson fading (CCIR good,
    moderate or poor, one each third; channel.draw_channel). With no fading H0 read 0.6% at
    -8 dB, with it 14.6-24.1%, poor 11 points above what a Rayleigh fade costs
    (docs/en/results.md); no single-station clip had it. Long clips are CTC only, so the
    teacher's reading of a faded signal (worse than the student's) is never taught.
    `flutter_p`: of those, the share with auroral flutter (10 Hz Doppler spread) instead.

    `repeat_p`: the chance that a word is sent twice (R R, 5NN 5NN, a call twice), as on the
    air. With fading alone S1 (st96x4) began to read `R R` as one `R` on strong signals
    (docs/en/results.md)."""
    n = int(duration * FS)
    base = float(r.choice([r.uniform(-15, -6), r.uniform(-6, 10), r.uniform(10, 35), 99.0], p=[0.4, 0.35, 0.2, 0.05]))
    f0 = float(r.uniform(450, 1150))
    sig = np.zeros(n, np.float32)
    words_all: list[str] = []
    skip: list[tuple[float, float]] = []
    t = float(r.uniform(0.2, 15.0)) if r.random() < 0.7 else float(r.uniform(0.2, 2.0))
    gaps = [(0.0, t)]            # stretches of noise only (s)
    wpm = 20.0
    while t < duration - 1.5:
        kp = KeyingParams(wpm=float(r.uniform(12, 40)))
        kp.dah_ratio = float(r.uniform(2.6, 3.6)) if r.random() < 0.5 else 3.0
        kp.jitter = float(r.uniform(0.0, 0.15)) if r.random() < 0.5 else 0.0
        short_word_gaps(r, kp)
        kp.rise_ms = float(r.uniform(2, 8))
        words = [callsign(r) if r.random() < 0.5 else random_word(r) for _ in range(int(r.integers(1, 7)))]
        if repeat_p:
            # half the repeats are the short words operators double (no WORDS entry is R or E)
            def twice(w: str) -> list[str]:
                if r.random() >= 0.5:
                    return [w, w]
                v = str(r.choice(["R", "E", "TU", "5NN", "599", "R", "E"]))
                return [w, v, v] if r.random() < 0.5 else [v, v, w]
            words = [v for w in words for v in (twice(w) if r.random() < repeat_p else [w])]
        env, ends = keying_envelope(r, words, kp)
        lead = int(t * FS)
        keep = [i for i, e in enumerate(ends) if lead + e <= n - int(0.3 * FS)]
        if not keep:
            break
        env = env[: ends[keep[-1]] + int(0.01 * FS)]
        snr = base if base >= 99 else base + float(r.uniform(-6, 6))
        amp = 1.0 if base >= 99 else float(np.sqrt(4 * 10 ** (snr / 10) * 2500.0 / (FS / 2)))
        f = f0 + float(r.uniform(-10, 10))
        seg = amp * env * tone(len(env), f, 0.0, r)
        if fading_p and r.random() < fading_p:
            from . import channel
            cls = "flutter" if flutter_p and r.random() < flutter_p else str(r.choice(["good", "moderate", "poor"]))
            seg = channel.watterson(seg, r, *channel.draw_channel(r, cls)).astype(np.float32)
        sig[lead: lead + len(env)] += seg
        words_all += words[: keep[-1] + 1]
        skip += [(t + s, t + e) for s, e in kp.spans if lead + e * FS <= lead + len(env)]
        wpm = kp.wpm
        end = (lead + len(env)) / FS
        t = end + float(r.uniform(1.0, 15.0))
        gaps.append((end, min(t, duration)))
    for a0, a1 in gaps:
        if carrier_p and a1 - a0 >= 3.0 and r.random() < carrier_p:
            c0 = a0 + 0.5 + float(r.uniform(0, max(0.0, a1 - a0 - 2.0 - 1.0)))
            c1 = min(a1 - 0.5, c0 + float(r.uniform(1.0, 20.0)))
            off = float(r.uniform(-40, 40)) if r.random() < 0.5 else float(r.uniform(40, 300)) * float(r.choice([-1.0, 1.0]))
            i0, i1 = int(c0 * FS), int(c1 * FS)
            env = np.ones(i1 - i0, np.float32)
            k = min(int(0.005 * FS), len(env) // 2)
            if k:
                env[:k], env[-k:] = np.linspace(0, 1, k), np.linspace(1, 0, k)
            snr = float(r.uniform(-5, 20))
            amp = 1.0 if base >= 99 else float(np.sqrt(4 * 10 ** (snr / 10) * 2500.0 / (FS / 2)))
            sig[i0:i1] += amp * env * tone(len(env), f0 + off, 0.0, r)
    if base >= 99:
        audio = sig + 0.001 * r.standard_normal(n).astype(np.float32)
    else:
        noise = r.standard_normal(n).astype(np.float32)
        if r.random() < 0.15:
            noise += qrn(r, n, 1.0)
        audio = sig + noise
    return Clip(_normalise(audio), " ".join(words_all), base, wpm, skip, f0=f0)


def _normalise(x: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if x.size else 1.0
    return (x / max(peak, 1e-9) * 0.9).astype(np.float32)


# Optional prosign tokens (students with num_classes 46): a run-together prosign is one
# symbol to an operator, so it gets one output class instead of two letters (which taught
# a causal model to emit a letter in the middle of a code: 6 = -.... read as B6). Class ids
# come after BLANK (41) so the first 42 classes keep the teacher's meaning; export folds
# them back into the two letters (see prosign.py).
PROSIGN_TOKENS = ["BK", "KN", "AR", "SK"]
PROSIGN_ID = {p: 42 + i for i, p in enumerate(PROSIGN_TOKENS)}
USE_PROSIGN_TOKENS = False      # set by train.py before the DataLoader forks


def encode(text: str, prosign_tokens: bool | None = None) -> list[int]:
    if prosign_tokens is None:
        prosign_tokens = USE_PROSIGN_TOKENS
    if not prosign_tokens:
        return [CHAR_TO_ID[c] for c in text]
    out: list[int] = []
    for wi, w in enumerate(text.split(" ")):
        if wi:
            out.append(CHAR_TO_ID[" "])
        if w in PROSIGN_ID and w in RUN_TOGETHER:
            out.append(PROSIGN_ID[w])
        else:
            out.extend(CHAR_TO_ID[c] for c in w)
    return out
