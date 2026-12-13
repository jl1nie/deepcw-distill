"""Closed-loop DXpedition pileup simulator: a virtual operator runs an hour of QSOs.

    python -m deepcw_distill.qsosim --decoder oracle  --minutes 10 --rate 4
    python -m deepcw_distill.qsosim --decoder engine  --minutes 10 --rate 4          # DeepCW as shipped
    python -m deepcw_distill.qsosim --decoder steered --model export/st96p_stream.onnx --minutes 10 --rate 4

The world: callers arrive as a Poisson process (`--rate` per minute), wait up to their
patience, and call after each of our "TU" / "AGN?" / partial "<frag>?" -- mostly once,
nearly all within 0.2-1.5 s -- and stop when they hear us transmit. Each caller
has its own pitch (spread around ours), level, speed, keyer and Watterson-like fading
(one complex Gaussian gain, continuous in time; the CCIR path delay is irrelevant for
CW). The receiver adds white noise and runs a FAST AGC. At most `--max-callers` call
at once.

Protocol (DXpedition): a call fully copied is answered at once with "<CALL> 5NN"; the
station replies "TU 5NN" etc.; we send "TU" (our call every 3-5 QSOs) and log it. A perfect
decoder makes 240-300 QSO/h, as on the air. If we send a wrong call, the station it
was meant for usually resends its call (costs time); sometimes it answers anyway
and the QSO is busted (scored 0). Nothing copied -> partial call if a fragment is
reliable, else "AGN?".

Decoders (all feed the same operator):
  oracle   knows every transmission; upper bound for the operator/protocol timing
  engine   DeepCW's reference streaming decoder (12 s windows every 1 s, posterior
           stitching), one channel at our pitch, no selection: the first callsign in
           the transcript is worked
  steered  a *_stream.onnx student on a grid of channels steered to 700 Hz, with
           per-character confidence; callers chosen by the selection rules
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import channel
from .decode import edit_distance
from . import pileup
from .synth import FS, KeyingParams, callsign, keying_envelope, qrn

PITCH = 700.0
DT = 0.1                      # simulation step, s
RESET_AFTER: float | None = 4.0   # streaming decoders: reset after this long with no character
STEP = int(DT * FS)
EXCH = {"5NN", "599", "TU", "R", "QSL", "73", "RR"}
REPORT = {"5NN", "599"}   # the part of the exchange a QSO needs
# a complete call: 1-3 character prefix with a letter, area digit, 1-4 letter suffix, optional /x.
# A copy missing its prefix ("2XZ") is a fragment, not a call.
CALL_RE = re.compile(r"^(?=[A-Z0-9]{0,2}[A-Z])[A-Z0-9]{1,3}\d[A-Z]{1,4}(/[A-Z0-9]{1,3})?$")


def is_call(w: str, my: str) -> bool:
    return w != my and w not in EXCH and w not in ("599", "5NN") and bool(CALL_RE.match(w))


def strip_de(w: str, my: str) -> str:
    """'DEJA1ABC' (DE run into the call) -> 'JA1ABC'."""
    return w[2:] if w.startswith("DE") and is_call(w[2:], my) else w


def is_fragment(w: str, my: str) -> bool:
    return len(w) >= 3 and w != my and w not in EXCH and w not in ("AGN", "DE", "QRZ")


def tx_seconds(text: str, wpm: float) -> float:
    env, _ = keying_envelope(np.random.default_rng(0), text.split(), KeyingParams(wpm=wpm))
    return len(env) / FS


# ------------------------------------------------------------------------- world
@dataclass
class Caller:
    call: str
    f: float
    snr: float
    wpm: float
    kp: KeyingParams
    fdop: float
    arrive: float
    leave: float
    gain: np.ndarray | None = None   # complex, 50 Hz, from `arrive`
    phase: float = 0.0
    worked: bool = False
    correcting: bool = False         # we sent its call wrong: it answers the right one with "TU"


@dataclass
class Tx:
    who: str          # callsign, or "" for us
    text: str
    t0: float
    t1: float
    f: float = PITCH
    snr: float = 0.0
    word_ends: list = field(default_factory=list)   # absolute end time of each word
    seen: int = 0                                    # oracle: words already emitted
    i0: int = 0
    sig: np.ndarray | None = None                    # rendered signal, until it is on the air


class World:
    def __init__(self, r: np.random.Generator, minutes: float, rate: float, my: str, max_callers: int = 10,
                 spread_hz: float = 150.0, span_hz: float = 450.0, backlog: int = 60, rate_end: float | None = None,
                 qrn: bool = False):
        self.r = r
        self.my = my
        self.minutes = minutes
        self.qrn = qrn
        self.rate0, self.rate1 = rate, rate if rate_end is None else rate_end
        self.max_callers = max_callers
        self.spread, self.span = spread_hz, span_hz
        self.n = int((minutes * 60 + 30) * FS)
        self.raw = np.zeros(self.n, np.float32)       # signals, before noise/AGC
        self.rx = np.zeros(self.n, np.float32)        # what the receiver delivers
        self.pos = 0                                   # samples delivered so far
        self.agc = StreamAGC(knee=float(r.uniform(3, 8)), decay_ms=float(r.uniform(50, 300)))
        self.pool: list[Caller] = []
        self.txs: list[Tx] = []
        self.calls_seen: set[str] = set()
        # the pileup is there from our first CQ: a backlog of waiting stations, then arrivals
        # whose rate goes linearly from `rate` to `rate_end` per minute over the run
        self.pool = [self._new_caller(0.0) for _ in range(backlog)]
        self.next_arrival = self._gap(0.0)
        self.last_cycle: list[tuple[float, str]] = []   # (start, call) of callers in the current listening cycle

    # -- population
    def rate(self, t: float) -> float:
        x = min(1.0, t / (self.minutes * 60.0))
        return self.rate0 + (self.rate1 - self.rate0) * x

    def _gap(self, t: float) -> float:
        return t + float(self.r.exponential(60.0 / max(self.rate(t), 1e-3)))

    def _new_caller(self, t: float) -> Caller:
        r = self.r
        while True:
            c = callsign(r)
            if c not in self.calls_seen and c != self.my:
                break
        self.calls_seen.add(c)
        u = r.random()
        snr = float(r.uniform(20, 32) if u < 0.10 else r.uniform(-12, -3) if u < 0.30 else r.uniform(-3, 12))
        f = PITCH + float(np.clip(r.normal(0, self.spread), -self.span, self.span))
        # keying, speed and channel exactly as the training scenes (pileup.py)
        kp = pileup._keying(r, pileup._wpm(r))
        fdop, _ = channel.draw_channel(r, pileup._chan(r))
        patience = float(r.uniform(900, 3600))      # DXpedition callers are persistent
        cl = Caller(c, f, snr, kp.wpm, kp, fdop, t, t + patience, phase=float(r.random() * 2 * np.pi))
        if fdop > 0:
            # copy: the strided view would pin the full audio-rate array (up to ~190 MB a caller)
            cl.gain = channel._gain_process(r, int((patience + 30) * FS), fdop)[:: FS // 50].copy()
        return cl

    def update_pool(self, t: float):
        while self.next_arrival <= t:
            self.pool.append(self._new_caller(self.next_arrival))
            self.next_arrival = self._gap(self.next_arrival)
        self.pool = [c for c in self.pool if not c.worked and c.leave > t]

    # -- transmissions
    def transmit(self, c: Caller, text: str, t0: float) -> Tx:
        env, ends = keying_envelope(self.r, text.split(), c.kp)
        i0 = int(t0 * FS)
        n = min(len(env), self.n - i0)
        if n <= 0:
            return Tx(c.call, text, t0, t0, c.f)
        env = env[:n]
        tt = (np.arange(n) + i0) / FS
        z = env * np.exp(1j * (2 * np.pi * c.f * tt + c.phase))
        if c.gain is not None:
            k = (tt - c.arrive) * 50.0
            g = np.interp(k, np.arange(len(c.gain)), c.gain.real) + 1j * np.interp(k, np.arange(len(c.gain)), c.gain.imag)
            z = z * g
        ps = 10 ** (c.snr / 10) * 2500.0 / (FS / 2)
        sig = (np.sqrt(4 * ps) * z.real).astype(np.float32)
        self.raw[i0:i0 + n] += sig
        tx = Tx(c.call, text, t0, t0 + n / FS, c.f, c.snr, [t0 + e / FS for e in ends], i0=i0, sig=sig)
        self.txs.append(tx)
        return tx

    def stop_callers(self, t: float):
        """Callers hear us start and stop by 0.2 s: calls not begun are dropped, calls under way
        cut off (5 ms fade)."""
        cut = int((t + 0.2) * FS)
        fade = int(0.005 * FS)
        keep = []
        for tx in self.txs:
            if tx.who and tx.sig is not None and tx.i0 + len(tx.sig) > cut:
                k = max(0, cut - tx.i0)
                rem = tx.sig[k:].copy()
                m = min(fade, len(rem))
                rem[:m] *= 1.0 - np.arange(1, m + 1, dtype=np.float32) / m   # leave a fade-out
                self.raw[tx.i0 + k:tx.i0 + len(tx.sig)] -= rem
                if k == 0:
                    continue                      # never went on the air
                tx.sig = tx.sig[:k]
                tx.t1 = cut / FS
                tx.word_ends = [e for e in tx.word_ends if e <= tx.t1]
            keep.append(tx)
        self.txs = keep

    @staticmethod
    def _caller_text(r: np.random.Generator, call: str) -> str:
        """In a pileup most callers send their call once, a few twice."""
        u = r.random()
        return f"{call} {call}" if u < 0.12 else f"DE {call}" if u < 0.17 else call

    def call_round(self, t_end: float, frag: str | None = None):
        """Callers answer our TU/AGN?/partial: staggered starts, max `max_callers` at once."""
        r = self.r
        self.update_pool(t_end)
        cand = []
        for c in self.pool:
            if frag:
                p = 0.9 if frag in c.call else 0.1
            else:
                p = 0.85
            if r.random() < p:
                cand.append(c)
        r.shuffle(cand)
        self.last_cycle = []
        for c in cand[: self.max_callers]:
            delay = float(r.uniform(2.0, 3.5) if r.random() < 0.03 else r.uniform(0.2, 1.5))   # late starters are rare
            self.transmit(c, self._caller_text(r, c.call), t_end + delay)
            self.last_cycle.append((t_end + delay, c.call))

    def answer(self, sent: str, t_end: float) -> tuple[str, Caller | None]:
        """We sent '<sent> 5NN'. Returns (what happened, station that answered). The station
        whose call it is sends its report ("TU" alone when it had to correct us), now and then
        with its call to confirm. A station whose call it nearly is (1-2 characters off) sends
        its call back, with or without "DE" and the report, as often as it takes (user,
        2026-12-13)."""
        r = self.r
        self.update_pool(t_end)
        exact = [c for c in self.pool if c.call == sent]
        delay = float(r.uniform(0.3, 1.0))
        if exact:
            c = exact[0]
            if c.correcting:
                c.correcting, reply = False, "TU"
            elif r.random() < 0.15:
                reply = f"R {c.call} 5NN" if r.random() < 0.5 else f"{c.call} 5NN TU"
            else:
                reply = str(r.choice(["TU 5NN", "5NN TU", "R 5NN", "5NN", "R TU 5NN", "TU 5NN TU"]))
            self.transmit(c, reply, t_end + delay)
            self._tailenders(t_end, c)
            return "ok", c
        recent = {call for _, call in self.last_cycle}
        near = sorted((edit_distance(c.call, sent), c.call, c) for c in self.pool if c.correcting or c.call in recent)
        if near and near[0][0] <= 2:
            c = near[0][2]
            c.correcting = True
            u = r.random()
            text = c.call if u < 0.5 else f"{c.call} {c.call}" if u < 0.8 else f"DE {c.call}"
            if r.random() < 0.5:
                text += " 5NN"
            self.transmit(c, text, t_end + delay)   # sends its call back
            return "correct", c
        # nobody: a few callers go again
        for _ in range(int(r.integers(1, 4))):
            if self.pool:
                c = self.pool[int(r.integers(0, len(self.pool)))]
                self.transmit(c, c.call, t_end + float(r.uniform(0.3, 1.5)))
        return "none", None

    def _tailenders(self, t_end: float, worked: Caller):
        others = [c for c in self.pool if c is not worked]
        if others and self.r.random() < 0.3:              # now and then one tail-ender
            c = others[int(self.r.integers(0, len(others)))]
            self.transmit(c, c.call, t_end + float(self.r.uniform(1.0, 3.0)))

    def active(self, t: float, audible_db: float = -12.0) -> bool:
        """Is anyone on the air now? (What the operator hears, whatever the decoder makes of it.)"""
        for tx in reversed(self.txs[-40:]):
            if tx.t0 <= t < tx.t1 and tx.snr >= audible_db:
                return True
        return False

    # -- receiver
    def advance(self, t: float) -> np.ndarray:
        """Deliver receiver audio up to time t; returns the new samples."""
        i1 = min(int(t * FS), self.n)
        if i1 <= self.pos:
            return np.zeros(0, np.float32)
        x = self.raw[self.pos:i1] + self.r.standard_normal(i1 - self.pos).astype(np.float32)
        if self.qrn:   # impulsive static: synth.qrn's bursts (0.2-3 per second, 2-15x the noise rms)
            x += qrn(self.r, len(x), 1.0)
        y = self.agc.process(x)
        self.rx[self.pos:i1] = y
        self.pos = i1
        for tx in self.txs[-60:]:
            if tx.sig is not None and tx.i0 + len(tx.sig) <= i1:
                tx.sig = None
        return y


class StreamAGC:
    """channel.fast_agc with state carried across calls (exact attack/decay recursion)."""

    def __init__(self, knee: float, attack_ms: float = 2.0, decay_ms: float = 150.0, blk: int = 4):
        self.knee, self.blk = knee, blk
        self.a_att = 1.0 - math.exp(-blk / (attack_ms * 1e-3 * FS))
        self.a_dec = math.exp(-blk / (decay_ms * 1e-3 * FS))
        self.e = knee

    def process(self, x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x)
        e, knee, b = self.e, self.knee, self.blk
        for i in range(0, len(x), b):
            seg = x[i:i + b]
            p = float(np.abs(seg).max())
            e = e + self.a_att * (p - e) if p > e else max(p, e * self.a_dec)
            out[i:i + b] = seg * min(1.0, knee / e)
        self.e = e
        return out


# ---------------------------------------------------------------------- decoders
@dataclass
class Token:
    text: str
    t_first: float
    t_end: float
    conf: float = 1.0
    f: float | None = None
    level: float = 0.0


class OracleDecoder:
    """Copies every transmission perfectly, 0.3 s after each word ends."""

    def __init__(self, world: World):
        self.w = world
        self.done = 0

    def step(self, t: float) -> list[Token]:
        out = []
        for tx in self.w.txs:
            words = tx.text.split()
            while tx.seen < len(tx.word_ends) and tx.word_ends[tx.seen] + 0.3 <= t:
                lv = next((c.snr for c in self.w.pool if c.call == tx.who), 0.0)
                out.append(Token(words[tx.seen], tx.t0, tx.word_ends[tx.seen], 1.0, tx.f, lv))
                tx.seen += 1
        return out


class _WordAssembler:
    """Turns a character stream (char, time, prob) into words."""

    def __init__(self, f: float | None, gap_s: float = 0.8):
        self.f, self.gap = f, gap_s
        self.cur: list[tuple[str, float, float]] = []
        self.last_t = -1e9

    def feed(self, chars: list[tuple[str, float, float]], horizon: float, level_fn=None) -> list[Token]:
        """`horizon`: audio time up to which the decoder has produced output. Words end at a
        decoded space, or when nothing has followed for `gap_s` of decoded audio."""
        out = []
        for ch, t, p in chars:
            if ch == " ":
                out += self._flush(level_fn)
            else:
                self.cur.append((ch, t, p))
                self.last_t = t
        if self.cur and horizon - self.last_t > self.gap:
            out += self._flush(level_fn)
        return out

    def _flush(self, level_fn) -> list[Token]:
        if not self.cur:
            return []
        tok = self.peek(level_fn)
        self.cur = []
        return [tok]

    def peek(self, level_fn=None) -> Token | None:
        """The word being assembled, as it stands."""
        if not self.cur:
            return None
        txt = strip_de("".join(c for c, _, _ in self.cur), "")
        t0, t1 = self.cur[0][1], self.cur[-1][1]
        conf = min(p for _, _, p in self.cur)
        lv = level_fn(t0, t1) if level_fn else 0.0
        return Token(txt, t0, t1, conf, self.f, lv)


class EngineDecoder:
    """DeepCW's reference streaming decoder (examples/python/decode_morse.py), one channel."""

    def __init__(self, world: World, engine: str = "third_party/deepcw-engine", model: str | None = None):
        sys.path.insert(0, str(Path(engine) / "examples/python"))
        import decode_morse as dm
        meta = dm.load_metadata(Path(engine) / "model.onnx.json")
        self.dec = dm.Decoder(Path(model or Path(engine) / "model.onnx"), meta)
        self.w = world
        self.next = 2.0
        self.asm = _WordAssembler(None, gap_s=1.5)   # commits come once a second
        self.pending = ""

    def step(self, t: float) -> list[Token]:
        out = []
        while t >= self.next:
            end = int(self.next * FS)
            text = self.dec.step(self.w.rx, end)
            self.next += 1.0
            # committed text has no timestamps: stamp words with the commit time minus the
            # stitcher's typical lag (freeze guard 2 s), i.e. roughly when they were on the air
            out += self.asm.feed([(c, self.next - 1.0 - 2.0, 1.0) for c in text], t - 2.0)
        return out


class Steer:
    """Pull the station at `f` to `out_pitch`: complex mix to 0 Hz, linear-phase FIR low-pass of
    half-width `bw` (so a band-pass of 2*bw around the station), mix up. Phase-continuous, so
    `f` may be retuned between calls (AFC)."""

    def __init__(self, f: float, bw: float = 450.0, out_pitch: float = PITCH, taps: int | None = None):
        self.f = f
        self.out_pitch = out_pitch
        taps = taps or max(63, int(4 * FS / (2 * bw)) | 1)
        k = np.arange(taps) - (taps - 1) / 2
        h = np.sinc(2 * bw / FS * k) * np.hamming(taps)
        self.h = (h / h.sum()).astype(np.float32)
        self.hist = np.zeros(taps - 1, np.complex64)
        self.ph_in = 0.0
        self.ph_out = 0.0
        self.delay = (taps - 1) / 2 / FS

    def process(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        if len(x) == 0:
            return np.zeros(0, np.float32), 0.0
        k = np.arange(1, len(x) + 1)
        ph = self.ph_in + 2 * np.pi * self.f * k / FS
        self.ph_in = float(ph[-1] % (2 * np.pi))
        zz = np.concatenate([self.hist, (x * np.exp(-1j * ph)).astype(np.complex64)])
        y = np.convolve(zz, self.h, mode="valid")
        self.hist = zz[-(len(self.h) - 1):]
        # level: power of the station's own carrier (+/- a few Hz: the block mean of baseband)
        nb = float(np.abs(y.mean()) ** 2)
        pho = self.ph_out + 2 * np.pi * self.out_pitch * k / FS
        self.ph_out = float(pho[-1] % (2 * np.pi))
        return np.real(y * np.exp(1j * pho)).astype(np.float32), nb


class SteeredDecoder:
    """A grid of channels, each a steered streaming student with per-character confidence."""

    def __init__(self, world: World, model: str, grid_hz: float = 50.0, span_hz: float = 450.0):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from stream_decode import StreamingDecoder
        self.w = world
        self.chans = []
        for f in np.arange(PITCH - span_hz, PITCH + span_hz + 1, grid_hz):
            dec = StreamingDecoder(model, reset_after_s=RESET_AFTER)
            self._patch(dec)
            self.chans.append((float(f), Steer(float(f)), dec, _WordAssembler(float(f)), []))
        self.t = 0.0

    @staticmethod
    def _patch(dec):
        """Make _emit also record (char, frame, prob) for each emitted character. The decoder's
        own _step keeps doing the rest (noise estimate, look-ahead skip, idle reset)."""
        dec.events = []

        def _emit(lp, self=dec):
            out = []
            for j, row in enumerate(lp):
                i = int(row.argmax())
                if i != self.prev and i != self.blank:
                    self.events.append((self.chars[i], self.frames_out + j, float(np.exp(row[i]))))
                    out.append(self.chars[i])
                self.prev = i
            self.frames_out += len(lp)
            return "".join(out)
        dec._emit = _emit

    def step(self, t: float, new: np.ndarray) -> list[Token]:
        out = []
        for f, st, dec, asm, lv in self.chans:
            y, nb = st.process(new)
            lv.append(nb)
            dec.push(y)
            ev, dec.events = dec.events, []
            chars = [(c, fr * 0.03 - st.delay, p) for c, fr, p in ev]   # output frame = 30 ms

            def level(t0, t1, lv=lv):
                a, b = max(0, int(t0 / DT) - 1), int(t1 / DT) + 1
                seg = lv[a:b]
                return 10 * math.log10(max(seg) + 1e-12) if seg else -120.0
            horizon = dec.frames_out * 0.03 - st.delay
            out += asm.feed(chars, horizon, level)
        return out


class _EngineBackend:
    """DeepCW's reference stitching decoder on one channel; words get the commit time - 2 s."""

    def __init__(self, dm, model: Path, meta: dict):
        self.dec = dm.Decoder(model, meta)
        self.buf: list[np.ndarray] = []
        self.n = 0
        self.next_n = FS
        self.latency = 2.5

    def push(self, y: np.ndarray, t0: float) -> tuple[list, float]:
        self.buf.append(y)
        self.n += len(y)
        out = []
        while self.n >= self.next_n:
            audio = np.concatenate(self.buf)
            self.buf = [audio]
            text = self.dec.step(audio, self.next_n)
            ts = t0 + self.next_n / FS - 2.0
            out += [(c, ts, 1.0) for c in text]
            self.next_n += FS
        return out, t0 + self.n / FS - 2.0


class _StreamBackend:
    """A *_stream.onnx student: characters with their audio time and posterior."""

    def __init__(self, model: str):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from stream_decode import StreamingDecoder
        self.dec = StreamingDecoder(model, reset_after_s=RESET_AFTER)
        SteeredDecoder._patch(self.dec)
        self.latency = 1.0

    def push(self, y: np.ndarray, t0: float) -> tuple[list, float]:
        self.dec.push(y)
        ev, self.dec.events = self.dec.events, []
        return [(c, t0 + fr * 0.03, p) for c, fr, p in ev], t0 + self.dec.frames_out * 0.03


class Skimmer:
    """Multi-channel front end: find every keyed signal, pull a channel filter onto it and keep it
    tuned (AFC), and run one decoder per channel.

    backend  narrow  DeepCW model_narrow.onnx, station pulled to 800 Hz, no extra filter
             wide    DeepCW model.onnx behind a `bw` Hz band-pass, station at 700 Hz
             stream  a *_stream.onnx student behind the same band-pass, with confidence
    """

    def __init__(self, world: World, backend: str = "narrow", model: str | None = None, bw: float = 50.0,
                 engine: str = "third_party/deepcw-engine", span_hz: float = 450.0, thresh_db: float = 6.0,
                 afc: float = 0.3):
        self.w, self.backend, self.bw, self.span, self.thresh, self.afc = world, backend, bw, span_hz, thresh_db, afc
        if backend in ("narrow", "wide"):
            sys.path.insert(0, str(Path(engine) / "examples/python"))
            import decode_morse as dm
            self.dm = dm
            name = "model_narrow.onnx" if backend == "narrow" else "model.onnx"
            self.model = Path(model) if model else Path(engine) / name
            self.meta = dm.load_metadata(Path(str(self.model) + ".json"))
        else:
            self.model = model
        self.chans: list[dict] = []
        self.next_det = 1.0
        self.latency = 2.5 if backend != "stream" else 1.0
        self.det_log: list[tuple[float, float]] = []      # (time, freq) of each new channel
        self.snap: list[tuple[float, list[float]]] = []   # channel frequencies after each detection

    def _detect(self) -> list[float]:
        n = int(1.5 * FS)
        x = self.w.rx[max(0, self.w.pos - n):self.w.pos]
        seg = 320                                         # 10 Hz bins, Welch average
        m = len(x) // seg
        if m < 2:
            return []
        p = (np.abs(np.fft.rfft(x[: m * seg].reshape(m, seg) * np.hanning(seg), axis=1)) ** 2).mean(0)
        f = np.fft.rfftfreq(seg, 1 / FS)
        band = np.where((f >= PITCH - self.span) & (f <= PITCH + self.span))[0]
        floor = float(np.median(p[band]))
        peaks = []
        for k in band:
            if p[k] >= p[k - 1] and p[k] > p[k + 1] and 10 * math.log10(p[k] / floor) >= self.thresh:
                a, b, c = np.log(p[k - 1:k + 2] + 1e-20)
                den = a - 2 * b + c
                peaks.append((float(f[k] + (0.5 * (a - c) / den if den else 0.0) * (f[1] - f[0])), float(p[k])))
        # keying sidebands / skirts of a strong signal: ignore a peak with a 15 dB stronger one within 60 Hz
        peaks = [(fk, pk) for fk, pk in peaks
                 if not any(abs(fj - fk) <= 60 and pj > pk * 10 ** 1.5 for fj, pj in peaks)]
        # persistence: a new signal must show up in two consecutive looks (0.5 s apart)
        prev, self.prev_peaks = getattr(self, "prev_peaks", []), [fk for fk, _ in peaks]
        known = [c["f"] for c in self.chans]
        return [fk for fk, _ in peaks
                if any(abs(fk - g) <= 20 for g in known) or any(abs(fk - g) <= 15 for g in prev)]

    def _open(self, f: float, t: float, new_len: int):
        out_pitch = 800.0                                 # DeepCW's channel centre, all backends
        bw = 450.0 if self.backend == "narrow" else self.bw / 2
        st = Steer(f, bw=bw, out_pitch=out_pitch)
        be = _StreamBackend(self.model) if self.backend == "stream" else _EngineBackend(self.dm, self.model, self.meta)
        start = max(0, self.w.pos - new_len - int(3.0 * FS))     # catch up on the last 3 s
        ch = dict(f=f, st=st, be=be, seen=t, t0=start / FS, lv=[], asm=_WordAssembler(f, gap_s=1.5))
        hist = self.w.rx[start:self.w.pos - new_len]
        self.chans.append(ch)
        self.det_log.append((t, f))
        return ch, hist

    def step(self, t: float, new: np.ndarray) -> list[Token]:
        out = []
        catch = []
        if t >= self.next_det:
            self.next_det = t + 0.5
            for f in self._detect():
                ch = min(self.chans, key=lambda c: abs(c["f"] - f), default=None)
                if ch is not None and abs(ch["f"] - f) <= 20.0:
                    ch["seen"] = t
                    ch["f"] += self.afc * (f - ch["f"])             # AFC: follow drift / refine
                    ch["st"].f = ch["f"]
                    ch["asm"].f = ch["f"]
                else:
                    catch.append(self._open(f, t, len(new)))
        self.chans = [c for c in self.chans if t - c["seen"] < 10.0]
        if catch or (self.snap and self.snap[-1][0] < t - 0.45):
            self.snap.append((t, [c["f"] for c in self.chans]))
        for c in self.chans:
            hist = next((h for cc, h in catch if cc is c), None)
            x = new if hist is None else np.concatenate([hist, new])
            y, nb = c["st"].process(x)
            c["lv"].append((t, nb))
            chars, horizon = c["be"].push(y, c["t0"] - c["st"].delay)

            def level(t0, t1, lv=c["lv"]):
                seg = [v for tt, v in lv if t0 - DT <= tt <= t1 + DT]
                return 10 * math.log10(max(seg) + 1e-12) if seg else -120.0
            out += c["asm"].feed(chars, horizon, level)
            c["level"] = level
        return out

    def pending(self) -> list[Token]:
        """Words on screen that have not ended yet."""
        return [k for c in self.chans if (k := c["asm"].peek(c.get("level"))) is not None]

    def reset(self):
        """Our transmission ended (the receiver was muted): fresh streaming decoders, so the
        calls that follow are heard from their first character. The reference engine decodes
        windows and has no state to reset."""
        for c in self.chans:
            if isinstance(c["be"], _StreamBackend):
                c["be"].dec.reset()


# ---------------------------------------------------------------------- operator
@dataclass
class Stats:
    qsos: int = 0
    busts: int = 0
    corrections: int = 0
    agn: int = 0
    partials: int = 0
    cq: int = 0
    first_caller: int = 0
    picks: int = 0
    log: list = field(default_factory=list)


class Operator:
    def __init__(self, world: World, my: str, wpm: float = 25.0, selective: bool = True,
                 theta: float = 0.9, strong_db: float = 15.0, react: float = 0.3, latency: float = 0.3):
        self.w, self.my, self.wpm = world, my, wpm
        # how long the decoder takes to show a word, and how long a silence must last
        # before we act (the engine commits text once a second)
        self.latency = latency
        self.quiet = 0.6 if latency < 1.0 else 1.5
        self.last_arrival = -1e9
        self.last_act = -1e9
        self.policy = "select"
        self.use_strong = True       # S9+ station first
        self.use_partial = True      # partial call when nothing complete was copied
        self.selective, self.theta, self.strong_db, self.react = selective, theta, strong_db, react
        self.stats = Stats()
        self.state = "idle"
        self.tokens: list[Token] = []
        self.tx_end = 0.0
        self.listen_from = 0.0
        self.sent = ""
        self.lock_f: float | None = None
        self.retries = 0
        self.corrected = 0                  # corrected calls sent this QSO
        self.fails = 0
        self.answering: Caller | None = None
        self.answer_kind = ""
        self.pending: list[Token] = []   # words on screen not yet ended (read once the caller stops)
        self.since_id, self.id_every = 0, 4

    def send(self, text: str, t: float) -> float:
        t0 = t + self.react
        self.w.stop_callers(t0)          # callers who hear us stop
        self.tx_end = t0 + tx_seconds(text, self.wpm)
        if getattr(self, "verbose", False):
            print(f"{t:7.1f} >>> {text}")
        self.listen_from = self.tx_end
        self.tokens = []
        self.last_arrival = -1e9
        return self.tx_end

    # merge duplicates (same word from neighbouring channels, close in time)
    @staticmethod
    def _merge(toks: list[Token]) -> list[Token]:
        best: dict[str, Token] = {}
        for k in toks:
            b = best.get(k.text)
            if b is None or k.conf > b.conf:
                best[k.text] = k
        return list(best.values())

    def step(self, t: float, new_tokens: list[Token]):
        if t < self.tx_end:
            return
        fresh = [k for k in new_tokens if k.t_end >= self.listen_from - 0.2]
        if fresh:
            self.tokens += fresh
            self.last_arrival = t
        if self.w.active(t):
            self.last_act = t
        if self.state == "idle":
            self.w.update_pool(t)
            if self.w.pool:
                self._cq(t)
            return
        if self.state == "calls":
            self._decide_call(t)
        elif self.state == "exchange":
            self._decide_exchange(t)

    def _cq(self, t: float):
        self.stats.cq += 1
        end = self.send(f"CQ {self.my}", t)
        self.w.call_round(end)
        self.state = "calls"

    def _burst_over(self, t: float) -> bool | None:
        """None: nobody came on within 2 s of our transmission. True: whoever was calling has
        stopped and the decoder has had time to catch up. False: still listening."""
        since = t - self.listen_from
        if self.last_act < self.listen_from:
            return None if since >= 2.0 else False
        return t - self.last_act >= 0.3 + self.latency

    def _words(self, all_: bool) -> list[Token]:
        """Words heard since our transmission; with all_, also those not yet ended."""
        extra = [k for k in self.pending if k.t_end >= self.listen_from - 0.2] if all_ else []
        return self.tokens + extra

    def _calls(self, all_: bool = False):
        toks = [k for k in self._words(all_) if is_call(k.text, self.my)]
        if self.selective:
            toks = [k for k in self._merge(toks) if k.conf >= self.theta]
        return toks

    def _decide_call(self, t: float):
        over = self._burst_over(t)
        if over is None:                       # silence: call CQ again
            self._cq(t)
            return
        calls = self._calls(over)
        # a fully copied call is answered at once (the pileup stops when we transmit); otherwise
        # wait for the burst to end before a partial call or AGN?
        if not over and not calls:
            return
        if calls:
            pick = self._choose(calls)
            self._log_pick(pick)
            self.sent = pick.text
            self.lock_f = pick.f
            self.retries = 0
            self.corrected = 0
            end = self.send(f"{pick.text} 5NN", t)
            self.answer_kind, self.answering = self.w.answer(pick.text, end)
            self.state = "exchange"
            return
        frag = self._fragment(over) if self.use_partial else None
        if frag:
            self.stats.partials += 1
            end = self.send(f"{frag}?", t)
            self.w.call_round(end, frag)
        else:
            self.stats.agn += 1
            end = self.send("AGN?", t)
            self.w.call_round(end)

    def _fragment(self, all_: bool = False) -> str | None:
        frags = [k for k in self._words(all_) if is_fragment(k.text, self.my)]
        if self.selective:
            frags = [k for k in frags if k.conf >= self.theta]
        frags.sort(key=lambda k: (-len(k.text), k.t_first))
        return frags[0].text[:4] if frags else None

    def _choose(self, calls: list[Token]) -> Token:
        if not self.selective or self.policy == "first":
            return min(calls, key=lambda k: k.t_end)
        lv = sorted((k.level for k in calls), reverse=True)
        if self.use_strong and len(lv) > 1 and lv[0] - lv[1] >= self.strong_db:
            return max(calls, key=lambda k: k.level)
        return min(calls, key=lambda k: (k.t_first, -k.conf))

    def _log_pick(self, pick: Token):
        self.stats.picks += 1
        if self.w.last_cycle:
            first = min(self.w.last_cycle)[1]
            self.stats.first_caller += int(first == pick.text)

    def _heard(self, all_: bool = False) -> list[Token]:
        toks = self._words(all_)
        if self.selective and self.lock_f is not None:
            toks = [k for k in toks if k.f is None or abs(k.f - self.lock_f) <= 75]
        return toks

    def _decide_exchange(self, t: float):
        over = self._burst_over(t)
        heard = self._heard(over is True)
        words = [k.text for k in heard]
        # a call 1-2 characters off what we sent is the station sending its call back (it may
        # also send the right one to confirm); others are tail-enders. Take the best reading:
        # copied most often, then the surest.
        near = [k for k in heard if is_call(k.text, self.my) and k.text != self.sent
                and edit_distance(k.text, self.sent) <= 2]
        corr = max(near, key=lambda k: (sum(j.text == k.text for j in near), k.conf)).text if near else None
        # the QSO needs the report, or "TU" alone once it had to correct us; a human reading a
        # garbled transcript still spots "5NN" inside a run of characters
        got_exch = any(w in REPORT or (self.corrected and w == "TU") for w in words) or (
            not self.selective and any(("5NN" in w or "599" in w) for w in words))
        # something call-like came back with the report, too far off to read as its call
        # ("JI4LT 5NN" copied "2I4LT 5NN" after we sent JI4R): it is correcting us
        rep_end = min((k.t_end for k in heard if k.text in REPORT), default=float("inf"))
        unread = any(k.text != self.sent and len(k.text) >= 3 and any(c.isdigit() for c in k.text)
                     and any(c.isalpha() for c in k.text) and k.text not in REPORT
                     and k.t_first <= rep_end + 0.3 for k in heard)
        if corr is None and got_exch and unread:
            corr = self.sent
        if not over and not (got_exch and corr is None and t - self.last_arrival >= 0.3):
            if over is None:                  # nobody answered within 2 s
                self._retry(t)
            return
        if corr:
            # not logged yet: send the call as now copied, until it answers "TU"
            if self.corrected >= 3:
                self.stats.agn += 1
                end = self.send("AGN?", t)
                self.w.call_round(end)
                self.state = "calls"
                return
            self.stats.corrections += 1
            self.corrected += 1
            self.retries = 0
            self.sent = corr
            end = self.send(f"{self.sent} 5NN", t)
            self.answer_kind, self.answering = self.w.answer(self.sent, end)
            return
        if got_exch:
            ok = self.answering is not None and self.answering.call == self.sent and self.answer_kind == "ok"
            if self.answering is not None:
                self.answering.worked = True
            if ok:
                self.stats.qsos += 1
            else:
                self.stats.busts += 1
            self.stats.log.append((round(t, 1), self.sent, ok))
            # "TU"; our call every 3-5 QSOs, and after a correction ("TU <MY>": on to the next)
            self.since_id += 1
            if self.corrected or self.since_id >= self.id_every:
                self.since_id, self.id_every = 0, int(self.w.r.integers(3, 6))
                end = self.send(f"TU {self.my}", t)
            else:
                end = self.send("TU", t)
            self.w.call_round(end)
            self.state = "calls"
            return
        self._retry(t)

    def _retry(self, t: float):
        if self.retries < 1:
            self.retries += 1
            end = self.send(f"{self.sent} 5NN", t)
            self.answer_kind, self.answering = self.w.answer(self.sent, end)
        else:
            self.stats.agn += 1
            end = self.send("AGN?", t)
            self.w.call_round(end)
            self.state = "calls"


# --------------------------------------------------------------------------- run
def run(decoder: str, minutes: float, rate: float, seed: int, model: str | None, my: str,
        theta: float, max_callers: int, grid_hz: float, verbose: bool, policy: str = "select",
        backlog: int = 60, rate_end: float | None = None, qrn: bool = False,
        use_strong: bool = True, use_partial: bool = True, backend: str = "narrow", bw: float = 50.0) -> dict:
    r = np.random.default_rng([seed, 7777])      # never the training scenes' seeds
    w = World(r, minutes, rate, my, max_callers, backlog=backlog, rate_end=rate_end, qrn=qrn)
    if decoder == "oracle":
        dec = OracleDecoder(w)
    elif decoder == "engine":
        dec = EngineDecoder(w, model=model)
    elif decoder == "steered":
        dec = SteeredDecoder(w, model, grid_hz=grid_hz)
    elif decoder == "skimmer":
        dec = Skimmer(w, backend=backend, model=model, bw=bw)
    else:
        raise ValueError(decoder)
    latency = {"oracle": 0.3, "engine": 2.5, "steered": 1.0}.get(decoder) or dec.latency
    op = Operator(w, my, selective=decoder != "engine", theta=theta, latency=latency)
    if decoder == "skimmer" and backend != "stream":
        op.theta = 0.0          # the reference decoder gives no confidence
    op.policy = policy
    op.verbose = verbose
    op.use_strong, op.use_partial = use_strong, use_partial
    t, t_end = 0.0, minutes * 60.0
    wall = time.time()
    while t < t_end:
        t = round(t + DT, 6)
        new = w.advance(t)
        if decoder == "skimmer" and t - DT < op.tx_end <= t:
            dec.reset()
        toks = dec.step(t, new) if decoder in ("steered", "skimmer") else dec.step(t)
        if decoder == "skimmer":
            op.pending = dec.pending()
        op.step(t, toks)
        if verbose and toks:
            print(f"{t:7.1f} [{op.state}] " + " ".join(f"{k.text}({k.conf:.2f}{'' if k.f is None else f'@{k.f:.0f}'})" for k in toks))
    s = op.stats
    fe = {}
    if decoder == "skimmer":
        # front end vs truth: frequency error of each new channel (nearest station on the air),
        # and coverage: was a channel within 25 Hz of each audible call when it ended?
        errs = []
        for td, fd in dec.det_log:
            on = [tx.f for tx in w.txs if tx.who and tx.t0 - 0.5 <= td <= tx.t1 + 2.0]
            if on:
                errs.append(min(abs(fd - f) for f in on))
        cov = tot = 0
        for tx in w.txs:
            if not tx.who or tx.snr < -12 or tx.t1 > t_end - 1:
                continue
            snap = next((fs for ts, fs in reversed(dec.snap) if ts <= tx.t1 + 0.6), None)
            tot += 1
            cov += int(snap is not None and any(abs(f - tx.f) <= 25 for f in snap))
        e = np.array(errs) if errs else np.zeros(1)
        fe = {"fe_err_med_hz": round(float(np.median(e)), 1), "fe_err_p90_hz": round(float(np.percentile(e, 90)), 1),
              "fe_within25_pct": round(100 * float(np.mean(e <= 25)), 1),
              "fe_coverage_pct": round(100 * cov / max(tot, 1), 1), "fe_channels_opened": len(dec.det_log)}
    return {**fe, "decoder": decoder if decoder != "skimmer" else f"skimmer-{backend}" + (f"-bp{bw:.0f}" if backend != "narrow" else ""),
            "policy": policy if decoder != "engine" else "first", "minutes": minutes,
            "rate_per_min": rate, "rate_end": w.rate1, "backlog": backlog, "qrn": qrn, "seed": seed, "cq": s.cq,
            "theta": theta, "strong": use_strong, "partial": use_partial,
            "qsos": s.qsos, "qso_per_hour": s.qsos * 60.0 / minutes, "busts": s.busts,
            "corrections": s.corrections, "agn": s.agn, "partials": s.partials,
            "first_caller_pct": 100.0 * s.first_caller / max(s.picks, 1),
            "callers_arrived": len(w.calls_seen), "wall_s": round(time.time() - wall, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoder", choices=["oracle", "engine", "skimmer", "steered"], default="oracle")
    ap.add_argument("--model", help="engine: model.onnx (default the shipped one); steered: *_stream.onnx")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--rate", type=float, default=6.0, help="new callers per minute at the start")
    ap.add_argument("--rate-end", type=float, default=3.0, help="... and at the end (linear)")
    ap.add_argument("--backlog", type=int, default=60, help="stations already waiting at our first CQ")
    ap.add_argument("--qrn", action="store_true", help="add impulsive static throughout the run")
    ap.add_argument("--backend", choices=["narrow", "wide", "stream"], default="narrow",
                    help="skimmer channel decoder: DeepCW narrow model / DeepCW model.onnx + band-pass / student + band-pass")
    ap.add_argument("--bw", type=float, default=50.0, help="skimmer channel band-pass width, Hz (wide/stream)")
    ap.add_argument("--no-strong", action="store_true", help="ablation: do not work an S9+ station first")
    ap.add_argument("--no-partial", action="store_true", help="ablation: never send a partial call")
    ap.add_argument("--policy", choices=["select", "first"], default="select",
                    help="select: earliest confident caller (S9+ first); first: the first callsign shown")
    ap.add_argument("--max-callers", type=int, default=10)
    ap.add_argument("--theta", type=float, default=0.9, help="confidence threshold (steered)")
    ap.add_argument("--grid-hz", type=float, default=50.0)
    ap.add_argument("--reset-after", type=float, default=4.0,
                    help="streaming decoders: reset the state after this many seconds with no character (0: never)")
    ap.add_argument("--my", default="XX9DX")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--json")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    global RESET_AFTER
    RESET_AFTER = a.reset_after or None
    rows = []
    for s in [int(x) for x in a.seeds.split(",")]:
        row = run(a.decoder, a.minutes, a.rate, s, a.model, a.my, a.theta, a.max_callers, a.grid_hz, a.verbose,
                  a.policy, a.backlog, a.rate_end, a.qrn, not a.no_strong, not a.no_partial, a.backend, a.bw)
        print(json.dumps(row), flush=True)
        rows.append(row)
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
