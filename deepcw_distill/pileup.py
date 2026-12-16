"""Operating-scene synthesis: pileups after a CQ, and the exchange once a QSO has started.

The decoder is a *steered single-station* decoder: the wanted station sits at the
receiver's pitch (600-800 Hz, where operators tune CW) and everything else in the
passband is interference to be ignored. A pileup is decoded by steering one decoder
to each caller (see scripts, step 4); which caller to work is application logic, not
something the model learns.

Every clip is built from noise-free stations, each with its own pitch, start, speed,
keying, level and Watterson channel, summed with one white-noise realisation and
passed through a fast AGC (CW is always run with AGC FAST, and without it strong
signals clip). Alongside the mixture we return `teacher_audio`: the wanted station
alone in the same noise, through its own AGC, so the teacher's targets are the ones
it would give if the interference were not there.

Levels use synth.py's SNR scale: average power over the clip at ~50 % keying duty
against noise in 2500 Hz, i.e. key-down power is about 3 dB above the quoted SNR.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import channel, synth
from .synth import FS, KeyingParams, callsign, keying_envelope, tone

SCENES = {"dense": 0.40, "strong": 0.10, "weak": 0.20, "qso": 0.25, "empty": 0.05}
# The CoreS3's scenes (SOTA/POTA activation, user 2026-12-15): pileups only after our own CQ,
# small (1-3 callers, 40 m), our frequency fixed; QSOs; and nobody in the channel. No dense
# skimmer pileups. Train with --scene-mix s3.
SCENES_S3 = {"cq": 0.60, "qso": 0.28, "empty": 0.12}
SCENE_MIXES = {"skimmer": SCENES, "s3": SCENES_S3}
CHANNEL_P = {"awgn": 0.40, "good": 0.20, "moderate": 0.25, "poor": 0.15}

EXCHANGE = ["599 BK", "5NN BK", "5NN TU", "R 599 BK", "R 5NN TU", "TU 599 BK", "BK TU 599 BK", "R TU 73",
            "TU", "TU E E", "73 TU", "QSL TU 73", "E E", "599", "5NN", "R", "BK", "TU 5NN"]


@dataclass
class Station:
    text: str
    f0: float
    start: float      # s
    wpm: float
    snr_db: float
    chan: str
    target: bool = False
    kd_skip: list = field(default_factory=list)
    cochannel: bool = False   # same pitch as the target but keyed after it: part of the label


@dataclass
class PileupClip:
    audio: np.ndarray
    teacher_audio: np.ndarray
    text: str
    snr_db: float
    scene: str
    stations: list[Station] = field(default_factory=list)
    kd_skip: list = field(default_factory=list)
    masked: bool = False      # zero-beat overlap nobody can separate (_make_zerobeat)


def _keying(r: np.random.Generator, wpm: float) -> KeyingParams:
    """Mostly electronic keyers: exact timing; a few with some jitter or a weighted dah."""
    kp = KeyingParams(wpm=wpm)
    if r.random() < 0.15:
        kp.jitter = float(r.uniform(0.02, 0.10))
    if r.random() < 0.2:
        kp.dah_ratio = float(r.uniform(2.8, 3.4))
    kp.rise_ms = float(r.uniform(2.0, 8.0))
    synth.short_word_gaps(r, kp)
    return kp


def _wpm(r: np.random.Generator) -> float:
    u = r.random()      # mostly 15-25 wpm; now and then a fast one (DXpeditions see 30-40 wpm callers)
    return float(r.uniform(15, 25) if u < 0.75 else r.uniform(12, 30) if u < 0.95 else r.uniform(30, 40))


def _call_text(r: np.random.Generator, call: str) -> str:
    # a caller sends the call once (POTA's CW guide; pileup etiquette), twice or after DE now
    # and then
    u = r.random()
    if u < 0.07:
        return f"{call} {call}"
    if u < 0.15:
        return f"DE {call}"
    return call


def _exchange_text(r: np.random.Generator) -> str:
    parts = [str(r.choice(EXCHANGE)) for _ in range(int(r.integers(1, 4)))]
    # 5NN (cut numbers) is far more common than 599 on the air
    parts = [p.replace("599", "5NN") if r.random() < 0.8 else p for p in parts]
    if r.random() < 0.1:   # the other station resends its call after we sent it wrong
        parts.insert(0, _call_text(r, callsign(r)))
    return " ".join(parts)


def _render(r: np.random.Generator, st: Station, n: int, sigma: float = 1.0,
            fit: bool = False) -> tuple[np.ndarray, str]:
    """Noise-free signal of one station in an n-sample clip (noise std `sigma`).

    With `fit`, words that would run past the end of the clip are dropped (the label must
    match the audio); otherwise the transmission is simply cut off at the end."""
    words = st.text.split()
    kp = _keying(r, st.wpm)
    env, ends = keying_envelope(r, words, kp)
    st.kd_skip = [(st.start + s, st.start + e) for s, e in kp.spans if st.start + e <= n / FS - 0.3]
    lead = int(st.start * FS)
    if fit:
        keep = [i for i, e in enumerate(ends) if lead + e <= n - int(0.3 * FS)]
        words = words[: keep[-1] + 1] if keep else []
        env = env[: ends[keep[-1]] + int(0.01 * FS)] if keep else env[:0]
    full = np.zeros(n, np.float32)
    seg = env[: max(0, n - lead)]
    full[lead: lead + len(seg)] = seg
    drift = float(r.uniform(-3, 3)) if r.random() < 0.1 else 0.0
    sig = full * tone(n, st.f0, drift, r)
    ps = sigma ** 2 * 10 ** (st.snr_db / 10) * 2500.0 / (FS / 2)  # average power at 50 % duty
    sig = sig * np.float32(np.sqrt(4 * ps))                          # key-down amplitude
    fdop, delay = channel.draw_channel(r, st.chan)
    sig = channel.watterson(sig, r, fdop, delay)
    return sig, " ".join(words)


def _chan(r: np.random.Generator) -> str:
    return str(r.choice(list(CHANNEL_P), p=list(CHANNEL_P.values())))


def _interferer_f(r: np.random.Generator, f_target: float) -> tuple[float, bool]:
    """Pitch of a non-wanted station; True if it is near zero beat with the target."""
    for _ in range(20):
        near = r.random() < 0.2
        d = r.uniform(15, 60) if near else r.uniform(60, 700)
        f = f_target + float(r.choice([-1, 1])) * d
        if 150 <= f <= 1500:
            return float(f), near
    return float(f_target + 300), False


# Two stations nobody can tell apart, not even by their beat note (user 2026-12-13): under
# 10 Hz apart (one beat is longer than a dit at 25 wpm) and the other no more than 3 dB weaker.
MASK_HZ = 10.0
MASK_DB = 3.0


def _make_zerobeat(r: np.random.Generator, duration: float, target_snr: float | None,
                   n_callers: int | None) -> PileupClip:
    """A DX pileup as the DistillCW demo draws it: 2-10 callers at once, most at zero beat
    (within ~30 Hz of the DX's pitch, user 2026-12-13), the others anywhere in a 1300 Hz band,
    all starting within a second or two at comparable strengths.

    The student learns from what it can hear: when a station at the wanted one's pitch (< MASK_HZ)
    overlaps it in time at less than MASK_DB under it, nobody can tell them apart, so the teacher
    hears the whole mix as well (and --ctc-gate drops the label unless the teacher still copies
    it). It is never taught to guess one of two equal signals."""
    n = int(duration * FS)
    f_t = float(r.uniform(600, 800))
    base = float(r.uniform(-6, 20)) if target_snr is None else target_snr
    k = int(r.integers(2, 11)) if n_callers is None else n_callers
    # the wanted station is the one the DX can pick out: often a few dB over the rest
    t_snr = base + float(r.uniform(-3, 12))
    t_start = float(r.uniform(0.2, 1.5))
    stations = [Station(_call_text(r, callsign(r)), f_t, t_start, _wpm(r), t_snr, _chan(r), target=True)]
    for _ in range(k - 1):
        if r.random() < 0.7:
            f = f_t + float(np.clip(r.normal(0, 30), -60, 60))
        else:
            f = f_t + float(r.choice([-1, 1])) * float(r.uniform(60, 650))
        f = float(np.clip(f, 150, 1500))
        start = float(np.clip(t_start + r.uniform(-1.0, 1.5), 0.0, duration - 1.0))
        stations.append(Station(_call_text(r, callsign(r)), f, start, _wpm(r), base + float(r.uniform(-6, 6)), _chan(r)))

    noise = r.standard_normal(n).astype(np.float32)
    mix = noise.copy()
    tgt = noise.copy()
    label = ""
    spans = []
    for st in stations:
        sig, txt = _render(r, st, n, fit=st.target)
        mix += sig
        nz = np.nonzero(sig)[0]
        spans.append((nz[0], nz[-1]) if len(nz) else (0, -1))
        if st.target:
            tgt += sig
            label = txt
            st.text = txt
    (a0, a1), tl = spans[0], stations[0].snr_db
    masked = any(abs(st.f0 - f_t) < MASK_HZ and st.snr_db > tl - MASK_DB and b0 <= a1 and b1 >= a0
                 for st, (b0, b1) in zip(stations[1:], spans[1:]))
    if masked:
        tgt = mix.copy()
    knee = float(r.uniform(3.0, 8.0))
    att, dec = float(r.uniform(1.0, 4.0)), float(r.uniform(50.0, 300.0))
    mix = channel.fast_agc(mix, r, knee, att, dec)
    tgt = channel.fast_agc(tgt, r, knee, att, dec)
    skip = [sp for st in stations if st.target for sp in st.kd_skip]
    return PileupClip(synth._normalise(mix), synth._normalise(tgt), label, t_snr, "zerobeat", stations, skip,
                      masked)


def _cq_offset(r: np.random.Generator) -> float:
    """A caller's offset from our pitch (as rigsim.caller_offset): 70 % within 30 Hz, all
    within 100 Hz."""
    if r.random() < 0.7:
        return float(r.uniform(-30, 30))
    return float(r.choice([-1.0, 1.0]) * r.uniform(30, 100))


def make_scene(r: np.random.Generator, duration: float = 12.0, scene: str | None = None,
               target_snr: float | None = None, n_callers: int | None = None,
               mix: dict | None = None) -> PileupClip:
    if scene == "zerobeat":
        return _make_zerobeat(r, duration, target_snr, n_callers)
    n = int(duration * FS)
    mix = mix or SCENES
    scene = scene or str(r.choice(list(mix), p=list(mix.values())))
    f_t = float(r.uniform(600, 800))
    stations: list[Station] = []
    placed: list[tuple[float, float]] = []   # cq: other callers' (pitch, start), else drawn below

    if scene in ("dense", "empty"):
        base = float(r.uniform(-6, 15)) if target_snr is None else target_snr
        k = int(r.integers(3, 11)) if n_callers is None else n_callers
        t_snr = base + float(r.uniform(-6, 6))
        others = [(base + float(r.uniform(-6, 6))) for _ in range(k - 1)]
    elif scene == "strong":
        t_snr = float(r.uniform(20, 35)) if target_snr is None else target_snr
        k = int(r.integers(3, 8)) if n_callers is None else n_callers
        others = [float(r.uniform(-6, 10)) for _ in range(k - 1)]
    elif scene == "weak":
        t_snr = float(r.uniform(-16, -4)) if target_snr is None else target_snr
        k = int(r.integers(1, 5)) if n_callers is None else n_callers
        others = [t_snr + float(r.uniform(-12, 6)) for _ in range(k - 1)]
    elif scene == "qso":
        t_snr = float(r.uniform(-14, 25)) if target_snr is None else target_snr
        k = int(r.integers(1, 4)) if n_callers is None else n_callers
        others = [t_snr + float(r.uniform(-15, 6)) for _ in range(k - 1)]
    elif scene == "cq":
        # back on receive after our CQ: 1-3 callers near our pitch, 0.3-1.5 s later; we answer
        # (and the label is) the strongest. The receiver's pitch is f_p; the wanted caller sits
        # where it called, and the channel view is centred on it as the front end would.
        f_p = f_t
        k = int(r.choice([1, 2, 3], p=[0.5, 0.3, 0.2])) if n_callers is None else n_callers
        base = float(r.uniform(-10, 20)) if target_snr is None else target_snr
        snrs = sorted((base + float(r.uniform(-6, 6)) for _ in range(k)), reverse=True)
        offs: list[float] = []
        while len(offs) < k:
            o = _cq_offset(r)
            if all(abs(o - p) >= 15 for p in offs):
                offs.append(o)
        f_t, t_snr = f_p + offs[0], snrs[0]
        t0 = float(r.uniform(0.3, 1.5))
        others = []
        for o, lv in zip(offs[1:], snrs[1:]):
            if abs(o - offs[0]) < 25 and lv > t_snr - 6:   # in the channel: separable only if weaker
                lv = t_snr - float(r.uniform(6, 12))
            others.append(lv)
            placed.append((f_p + o, float(np.clip(t0 + r.uniform(-0.3, 1.0), 0.1, duration - 1.0))))
    else:
        raise ValueError(scene)

    t_text = _exchange_text(r) if scene == "qso" else _call_text(r, callsign(r))
    t_start = t0 if scene == "cq" else float(r.uniform(0.2, min(3.0, 0.25 * duration)))
    if scene == "cq":
        # the rest of the 40 m band: 0-2 stations farther off, outside the channel
        for _ in range(int(r.choice([0, 1, 2], p=[0.4, 0.4, 0.2]))):
            f = f_t + float(r.choice([-1, 1])) * float(r.uniform(150, 600))
            others.append(float(r.uniform(-6, 20)))
            placed.append((f, float(r.uniform(0.0, duration - 1.0))))
    if scene != "empty":
        stations.append(Station(t_text, f_t, t_start, _wpm(r), t_snr, _chan(r), target=True))
    for i, lv in enumerate(others):
        if scene == "cq":
            f, start = placed[i]
            stations.append(Station(_call_text(r, callsign(r)), f, start, _wpm(r), lv, _chan(r)))
            continue
        f, near = _interferer_f(r, f_t)
        if near and lv > t_snr - 6:    # keep zero-beat callers separable: >= 6 dB under the target
            lv = t_snr - float(r.uniform(6, 12))
        if scene == "empty":           # nobody at the receiver's pitch
            f = f_t + float(r.choice([-1, 1])) * float(r.uniform(120, 600))
        start = float(np.clip(t_start + r.uniform(-1.5, 4.0), 0.0, duration - 1.0))
        text = _exchange_text(r) if scene == "qso" and r.random() < 0.3 else _call_text(r, callsign(r))
        stations.append(Station(text, f, start, _wpm(r), lv, _chan(r)))

    noise = r.standard_normal(n).astype(np.float32)
    if r.random() < 0.15:          # impulsive static (QRN), as synth.make_clip; part of the noise,
        noise += synth.qrn(r, n, 1.0)  # so the teacher hears it too
    mix = noise.copy()
    tgt = noise.copy()
    label = ""
    for st in stations:
        sig, txt = _render(r, st, n, fit=st.target)
        mix += sig
        if st.target:
            tgt += sig
            label = txt
            st.text = txt
            t_end = (np.nonzero(sig)[0][-1] + 1) / FS if np.any(sig) else st.start
    # a station on the target's pitch that calls once the target has finished (a late caller /
    # tail-ender at zero beat): separable in time at any strength, so it is copied too
    if scene in ("dense", "weak", "qso") and label and r.random() < 0.2:
        st = Station(_call_text(r, callsign(r)), f_t + float(r.uniform(-40, 40)), t_end + float(r.uniform(0.3, 1.5)),
                     _wpm(r), t_snr + float(r.uniform(-6, 10)), _chan(r), cochannel=True)
        if st.start < duration - 2.0:
            sig, txt = _render(r, st, n, fit=True)
            if txt:
                mix += sig
                tgt += sig
                st.text = txt
                label = label + " " + txt
                stations.append(st)
    knee = float(r.uniform(3.0, 8.0))           # AGC threshold above the noise (sigma = 1)
    att, dec = float(r.uniform(1.0, 4.0)), float(r.uniform(50.0, 300.0))
    mix = channel.fast_agc(mix, r, knee, att, dec)
    tgt = channel.fast_agc(tgt, r, knee, att, dec)
    skip = [sp for st in stations if st.target or st.cochannel for sp in st.kd_skip]
    return PileupClip(synth._normalise(mix), synth._normalise(tgt), label,
                      t_snr if scene != "empty" else float("nan"), scene, stations, skip)


def fixed_pileup_set(n: int = 48, seed: int = 4321, duration: float = 11.5) -> dict[str, tuple]:
    """Deterministic operating-scene eval sets: name -> (audio [n,N], teacher_audio, texts, clips)."""
    specs = {
        "qso_clean": dict(scene="qso", n_callers=1, target_snr=10.0),
        "qso_-10": dict(scene="qso", n_callers=1, target_snr=-10.0),
        "qso_qrm": dict(scene="qso", n_callers=3, target_snr=0.0),
        "dense3": dict(scene="dense", n_callers=3, target_snr=5.0),
        "dense6": dict(scene="dense", n_callers=6, target_snr=5.0),
        "dense10": dict(scene="dense", n_callers=10, target_snr=5.0),
        "strong": dict(scene="strong", n_callers=5),
        "weak": dict(scene="weak", n_callers=3, target_snr=-10.0),
        "empty": dict(scene="empty", n_callers=4, target_snr=5.0),
        "zb3": dict(scene="zerobeat", n_callers=3, target_snr=5.0),
        "zb10": dict(scene="zerobeat", n_callers=10, target_snr=5.0),
    }
    out = {}
    for j, (name, kw) in enumerate(specs.items()):
        r = np.random.default_rng([seed, j])
        clips = [make_scene(r, duration, **kw) for _ in range(n)]
        out[name] = (np.stack([c.audio for c in clips]), np.stack([c.teacher_audio for c in clips]),
                     [c.text for c in clips], clips)
    return out


def is_call(w: str) -> bool:
    return any(c.isdigit() for c in w) and any(c.isalpha() for c in w) and w not in ("599", "5NN")


def score(hyps: list[str], refs: list[str], clips: list | None = None) -> dict[str, float]:
    """CER, callsign recall (a reference callsign appears as a whole word in the output),
    and false callsigns (output callsign-like words not in the reference) per clip.

    With `clips`, only the wanted station counts: a late caller at its pitch (cochannel
    tail-ender) is neither required nor a false call, and its words are dropped from the
    output before the CER (operators don't work tail-enders off the wanted channel)."""
    from .decode import cer
    if clips is not None:
        refs = [next((s.text for s in c.stations if s.target), "") for c in clips]
        extra = [{w for s in c.stations if s.cochannel for w in s.text.split()} for c in clips]
        hyps = [" ".join(w for w in h.split() if w not in x) for h, x in zip(hyps, extra)]
    hit = tot = false = 0
    for h, ref in zip(hyps, refs):
        rc = {w for w in ref.split() if is_call(w)}
        hw = set(h.split())
        tot += len(rc)
        hit += len(rc & hw)
        false += len({w for w in hw if is_call(w)} - rc)
    out = {"false_calls": false / max(len(hyps), 1), "chars": sum(len(h) for h in hyps) / max(len(hyps), 1)}
    if any(refs):
        out["cer"] = cer(hyps, refs)
    if tot:
        out["call"] = 100.0 * hit / tot
    return out
