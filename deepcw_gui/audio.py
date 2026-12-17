"""Audio sources for the GUI: a WAV file or a sound card, both delivered at 3200 Hz.

Resampling is stateful and numpy-only (no scipy in the binaries): a windowed-sinc low-pass
(cutoff 1500 Hz, well above the 400-1200 Hz the model looks at) evaluated at each 3200 Hz
output instant from a table of phase filters (Resampler).
"""
from __future__ import annotations

import queue

import numpy as np

FS = 3200


class Resampler:
    """Stateful resampler to 3200 Hz. Each output sample is the input low-passed (windowed
    sinc, cutoff 1500 Hz, Blackman window over 8*fs_in/cutoff taps) evaluated at the output's
    own instant, k*step - c input samples (c = taps // 2, the filter's delay).

    The ratio fs_in/fs_out is rational for every usual rate (8000/3200 = 5/2, 44100/3200 =
    441/32, 48000/3200 = 15), so an output falls at one of L phases between input samples; the
    L phase filters (taps + 1 coefficients each) are made once and picked by integer arithmetic.
    Until 2026-12-17 the low-passed signal was interpolated linearly instead, which left an
    image of a strong tone f at 1600 - f Hz (-30 dB for 900 Hz) with 8 kHz input (the IC-705's
    network audio): docs/en/model_family_plan.md, viewpoint 4. Blocks of any size give the same
    output as one long block."""

    MAX_PHASES = 256

    def __init__(self, fs_in: float, fs_out: float = FS, cutoff: float = 1500.0):
        self.fs_in, self.fs_out = float(fs_in), float(fs_out)
        self.step = self.fs_in / self.fs_out          # input samples per output sample
        if self.step == 1.0:
            self.table = None
            return
        taps = int(8 * self.fs_in / cutoff) | 1
        c = taps // 2
        L = next((l for l in range(1, self.MAX_PHASES + 1)
                  if abs(self.step * l - round(self.step * l)) < 1e-9), self.MAX_PHASES)
        self.L, self.P, self.c = L, int(round(self.step * L)), c
        m = np.arange(taps + 1)
        t = np.arange(L)[:, None] / L + c - m[None, :]          # time from the tap to the output
        w = np.where(np.abs(t) <= c, 0.42 + 0.5 * np.cos(np.pi * t / c) + 0.08 * np.cos(2 * np.pi * t / c), 0.0)
        h = np.sinc(2 * cutoff / self.fs_in * t) * w
        self.table = (h / h.sum(1, keepdims=True)).astype(np.float32)
        self.buf = np.zeros(2 * c, np.float32)        # zeros before the input: the first output's taps
        self.base = -2 * c                            # absolute index of buf[0]
        self.n = 0                                    # input samples received
        self.k = 0                                    # next output

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if self.table is None:
            return x
        self.buf = np.concatenate([self.buf, x])
        self.n += len(x)
        L, P, c = self.L, self.P, self.c
        # output k sits at (k*P - c*L) / L input samples; it needs input up to floor of that + c + 1
        k_end = self.k
        while ((k_end * P - c * L) // L) + c + 1 <= self.n - 1:
            k_end += 1
        if k_end == self.k:
            return np.zeros(0, np.float32)
        num = np.arange(self.k, k_end, dtype=np.int64) * P - c * L
        i, ph = num // L, num % L
        first = i - c - self.base                     # buf index of each output's first tap
        win = self.buf[first[:, None] + np.arange(2 * c + 2)[None, :]]
        out = np.einsum("ij,ij->i", win, self.table[ph]).astype(np.float32)
        self.k = k_end
        # keep what the next output needs
        nxt = ((self.k * P - c * L) // L) - c
        drop = nxt - self.base
        if drop > 0:
            self.buf = self.buf[drop:]
            self.base += drop
        return out


class WavSource:
    """Reads a sound file block by block (mono mix), resampled to 3200 Hz."""

    def __init__(self, path: str):
        import soundfile as sf
        self.f = sf.SoundFile(path)
        self.rs = Resampler(self.f.samplerate)
        self.duration = self.f.frames / self.f.samplerate
        self.done = False

    def read(self, seconds: float) -> np.ndarray:
        if self.done:
            return np.zeros(0, np.float32)
        x = self.f.read(int(seconds * self.f.samplerate), dtype="float32", always_2d=True)
        if len(x) == 0:
            self.done = True
            return np.zeros(0, np.float32)
        return self.rs(x.mean(1))

    @property
    def position(self) -> float:
        return self.f.tell() / self.f.samplerate

    def close(self) -> None:
        self.f.close()


def list_input_devices() -> list[tuple[int, str]]:
    """[(index, name)] of input devices; empty if PortAudio is missing."""
    try:
        import sounddevice as sd
    except OSError:
        return []
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            api = sd.query_hostapis(d["hostapi"])["name"]
            out.append((i, f"{d['name']} ({api})"))
    return out


class SoundcardSource:
    """Live input from a sound card (first channel), resampled to 3200 Hz."""

    def __init__(self, device: int | None = None, fs: int | None = None):
        import sounddevice as sd
        info = sd.query_devices(device, "input")
        self.fs = int(fs or info["default_samplerate"] or 48000)
        self.rs = Resampler(self.fs)
        self.q: queue.Queue = queue.Queue()
        self.overflows = 0

        def cb(indata, frames, t, status):
            if status.input_overflow:
                self.overflows += 1
            self.q.put(indata[:, 0].copy())
        self.stream = sd.InputStream(device=device, channels=1, samplerate=self.fs, dtype="float32",
                                     blocksize=int(self.fs * 0.05), callback=cb)
        self.stream.start()
        self.done = False

    def read(self, seconds: float = 0.0) -> np.ndarray:
        """Everything captured since the last call (the argument is ignored: live input)."""
        blocks = []
        while True:
            try:
                blocks.append(self.q.get_nowait())
            except queue.Empty:
                break
        return self.rs(np.concatenate(blocks)) if blocks else np.zeros(0, np.float32)

    def close(self) -> None:
        self.stream.stop()
        self.stream.close()
