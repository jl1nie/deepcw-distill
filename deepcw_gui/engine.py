"""Decoding engine of the GUI: no Qt here, so it can be tested and reused headless.

Audio arrives at 3200 Hz in blocks of any size. The engine keeps the last 30 s, finds keyed
signals in the passband (as qsosim.Skimmer does), pulls a channel filter onto each one, keeps
it tuned (AFC) and runs one streaming student per channel (scripts/stream_decode.py, with its
idle reset). In single mode there is one channel, placed by the user, that never closes.
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))
from stream_decode import StreamingDecoder, needs_idle_reset  # noqa: E402

from deepcw_distill.qsosim import Steer  # noqa: E402

FS = 3200
OUT_PITCH = 800.0          # every channel is pulled to DeepCW's 800 Hz before the decoder
WF_FFT = 640               # waterfall: 5 Hz bins
WF_HOP = 320               # one row per 0.1 s


@dataclass
class Channel:
    f: float
    pinned: bool
    st: Steer
    dec: StreamingDecoder
    opened: float           # stream time (s)
    seen: float
    lines: list = field(default_factory=list)  # [stream time of first char, text] per transmission
    last_char: float = -1e9
    level_db: float = -120.0
    spec: list = field(default_factory=list)   # recent decoder input frames [65]
    _nb: list = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.f:7.1f} Hz"


class Engine:
    def __init__(self, model: str, bw: float = 50.0, lo: float = 300.0, hi: float = 1500.0,
                 thresh_db: float = 6.0, max_channels: int = 12, close_after: float = 20.0,
                 reset_after: float | None = 4.0, afc: float = 0.3, spec_seconds: float = 6.0,
                 decoder_kw: dict | None = None):
        self.model, self.bw, self.lo, self.hi = model, bw, lo, hi
        self.decoder_kw = decoder_kw or {}   # more StreamingDecoder arguments (replay_chunks, onset)
        self.thresh, self.max_channels, self.close_after = thresh_db, max_channels, close_after
        # the idle reset only if the model's reach needs it (stream_decode.needs_idle_reset)
        meta = json.loads(Path(model + ".json").read_text())
        self.reset_after = reset_after if needs_idle_reset(meta) else None
        self.afc = afc
        self.spec_frames = int(spec_seconds * FS / 48)
        self.mode = "skimmer"               # or "single"
        self.buf = np.zeros(30 * FS, np.float32)
        self.n = 0                          # samples received
        self.channels: list[Channel] = []
        self.closed: list[tuple[float, float, str]] = []   # (time, freq, text) of closed channels
        self.wf_rows: list[np.ndarray] = []
        self._wf_pending = np.zeros(0, np.float32)
        self._next_det = 0.5
        self._prev_peaks: list[float] = []
        self._cur = 0                       # samples of the block being processed (not yet fed)
        self.cpu_s = 0.0

    # ---------------------------------------------------------------- input
    @property
    def t(self) -> float:
        return self.n / FS

    def _recent(self, n: int) -> np.ndarray:
        n = min(n, self.n, len(self.buf))
        i = self.n % len(self.buf)
        return np.concatenate([self.buf[i - n:], self.buf[:i]])[-n:] if n > i else self.buf[i - n:i]

    def push(self, x: np.ndarray) -> None:
        """Feed audio at 3200 Hz."""
        t0 = time.perf_counter()
        x = np.asarray(x, np.float32)
        for k in range(0, len(x), 320):          # 0.1 s steps: detection and AFC run between them
            self._step(x[k:k + 320])
        self.cpu_s += time.perf_counter() - t0

    def _step(self, x: np.ndarray) -> None:
        L = len(self.buf)
        i = self.n % L
        if len(x) <= L - i:
            self.buf[i:i + len(x)] = x
        else:
            self.buf[i:] = x[:L - i]
            self.buf[:len(x) - (L - i)] = x[L - i:]
        self.n += len(x)
        self._cur = len(x)
        self._waterfall(x)
        if self.mode == "skimmer" and self.t >= self._next_det:
            self._next_det = self.t + 0.5
            self._track()
        for ch in self.channels:
            self._feed(ch, x)
        self._cur = 0
        if self.mode == "skimmer":
            for ch in [c for c in self.channels if not c.pinned and self.t - c.seen > self.close_after]:
                self._close(ch)

    # ---------------------------------------------------------------- waterfall
    def _waterfall(self, x: np.ndarray) -> None:
        self._wf_pending = np.concatenate([self._wf_pending, x])
        win = np.hanning(WF_FFT).astype(np.float32)
        while len(self._wf_pending) >= WF_HOP:
            self._wf_pending = self._wf_pending[WF_HOP:]
            seg = self._recent(WF_FFT + len(self._wf_pending))[:WF_FFT]
            if len(seg) < WF_FFT:
                continue
            p = np.abs(np.fft.rfft(seg * win)) ** 2
            self.wf_rows.append(10 * np.log10(p + 1e-12).astype(np.float32))

    @staticmethod
    def wf_freqs() -> np.ndarray:
        return np.fft.rfftfreq(WF_FFT, 1 / FS)

    # ---------------------------------------------------------------- detection (qsosim.Skimmer)
    def _detect(self) -> list[float]:
        x = self._recent(int(1.5 * FS))
        seg = 320                                         # 10 Hz bins, Welch average
        m = len(x) // seg
        if m < 2:
            return []
        p = (np.abs(np.fft.rfft(x[: m * seg].reshape(m, seg) * np.hanning(seg), axis=1)) ** 2).mean(0)
        f = np.fft.rfftfreq(seg, 1 / FS)
        band = np.where((f >= self.lo) & (f <= self.hi))[0]
        floor = float(np.median(p[band])) + 1e-20
        peaks = []
        for k in band:
            if p[k] >= p[k - 1] and p[k] > p[k + 1] and 10 * math.log10(p[k] / floor) >= self.thresh:
                a, b, c = np.log(p[k - 1:k + 2] + 1e-20)
                den = a - 2 * b + c
                peaks.append((float(f[k] + (0.5 * (a - c) / den if den else 0.0) * (f[1] - f[0])), float(p[k])))
        # keying sidebands / skirts of a strong signal: ignore a peak with a 15 dB stronger one within 60 Hz
        peaks = [(fk, pk) for fk, pk in peaks
                 if not any(abs(fj - fk) <= 60 and pj > pk * 10 ** 1.5 for fj, pj in peaks)]
        prev, self._prev_peaks = self._prev_peaks, [fk for fk, _ in peaks]
        known = [c.f for c in self.channels]
        # persistence: a new signal must show up in two consecutive looks (0.5 s apart)
        return [fk for fk, _ in peaks
                if any(abs(fk - g) <= 20 for g in known) or any(abs(fk - g) <= 15 for g in prev)]

    def _track(self) -> None:
        for f in self._detect():
            ch = min(self.channels, key=lambda c: abs(c.f - f), default=None)
            if ch is not None and abs(ch.f - f) <= 20.0:
                ch.seen = self.t
                if not ch.pinned:
                    ch.f += self.afc * (f - ch.f)            # AFC: follow drift / refine
                    ch.st.f = ch.f
            elif len(self.channels) < self.max_channels:
                self.open(f)

    # ---------------------------------------------------------------- channels
    def open(self, f: float, pinned: bool = False, catch_up: float = 3.0) -> Channel:
        dec = StreamingDecoder(self.model, reset_after_s=self.reset_after, **self.decoder_kw)
        ch = Channel(f=f, pinned=pinned, st=Steer(f, bw=self.bw / 2, out_pitch=OUT_PITCH), dec=dec,
                     opened=self.t, seen=self.t)

        def on_spec(spec, ch=ch):
            ch.spec.extend(spec)
            del ch.spec[:-self.spec_frames]
        dec.on_spec = on_spec
        self.channels.append(ch)
        # catch up on the last seconds, up to the block being processed (the loop feeds that)
        hist = self._recent(int(catch_up * FS) + self._cur)[: -self._cur or None]
        if len(hist):
            self._feed(ch, hist)
        return ch

    def _feed(self, ch: Channel, x: np.ndarray) -> None:
        y, nb = ch.st.process(x)
        ch._nb = (ch._nb + [nb])[-10:]
        ch.level_db = 10 * math.log10(max(ch._nb) + 1e-12)
        self._text(ch, ch.dec.push(y))

    LINE_GAP = 3.0   # s without a character: the next one starts a new line (a new transmission)

    def _text(self, ch: Channel, s: str) -> None:
        if not s:
            return
        if s.strip():
            if not ch.lines or self.t - ch.last_char > self.LINE_GAP:
                ch.lines.append([self.t, ""])
                s = s.lstrip()
            ch.last_char = self.t
            ch.seen = self.t
        if ch.lines:
            ch.lines[-1][1] += s

    @staticmethod
    def text(ch: Channel) -> str:
        return "\n".join(" ".join(t.split()) for _, t in ch.lines)

    def _close(self, ch: Channel) -> None:
        self.channels.remove(ch)
        txt = " / ".join(" ".join(t.split()) for _, t in ch.lines if t.strip())
        if txt:
            self.closed.append((ch.opened, ch.f, txt))

    def close(self, ch: Channel) -> None:
        if ch in self.channels:
            self._close(ch)

    def set_single(self, f: float) -> Channel:
        """Single-channel mode: one channel at f (Hz), kept until replaced."""
        self.mode = "single"
        for ch in list(self.channels):
            self._close(ch)
        return self.open(f, pinned=True)

    def set_skimmer(self) -> None:
        self.mode = "skimmer"
        for ch in self.channels:
            ch.pinned = False

    def flush(self) -> None:
        for ch in self.channels:
            self._text(ch, ch.dec.flush())
