"""Audio sources for the GUI: a WAV file or a sound card, both delivered at 3200 Hz.

Resampling is stateful and numpy-only (no scipy in the binaries): a windowed-sinc low-pass
at the input rate (cutoff 1500 Hz, well above the 400-1200 Hz the model looks at), then
linear interpolation onto the 3200 Hz grid. The input is oversampled at least 2.5x relative
to the passband, so the interpolation error stays far below the receiver noise.
"""
from __future__ import annotations

import queue

import numpy as np

FS = 3200


class Resampler:
    def __init__(self, fs_in: float, fs_out: float = FS, cutoff: float = 1500.0):
        self.fs_in, self.fs_out = float(fs_in), float(fs_out)
        self.step = self.fs_in / self.fs_out          # input samples per output sample
        if self.step == 1.0:
            self.h = None
        else:
            taps = int(8 * self.fs_in / cutoff) | 1
            k = np.arange(taps) - taps // 2
            h = np.sinc(2 * cutoff / self.fs_in * k) * np.blackman(taps)
            self.h = (h / h.sum()).astype(np.float32)
            self.hist = np.zeros(taps - 1, np.float32)
        self.pos = 1.0                                 # next output position in yy (index 0 = previous block's last sample)
        self.prev = np.zeros(1, np.float32)            # last filtered sample of the previous block

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if self.h is None:
            return x
        z = np.concatenate([self.hist, x])
        y = np.convolve(z, self.h, mode="valid")       # len(x) samples, delayed by taps//2
        self.hist = z[-(len(self.h) - 1):]
        # y[-1] of the previous block sits at index 0 of yy, so positions run from 0
        yy = np.concatenate([self.prev, y])
        n_out = int(np.floor((len(yy) - 1 - self.pos) / self.step)) + 1
        if n_out <= 0:
            self.pos -= len(y)
            self.prev = yy[-1:]
            return np.zeros(0, np.float32)
        p = self.pos + self.step * np.arange(n_out)
        out = np.interp(p, np.arange(len(yy)), yy).astype(np.float32)
        self.pos = p[-1] + self.step - len(y)
        self.prev = yy[-1:]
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
