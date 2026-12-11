"""Batch generators: on-the-fly synthetic CW, plus optional unlabeled real audio."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from . import synth
from .synth import FS


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    elif sw == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128.0
    else:
        raise ValueError(f"{path}: unsupported sample width {sw}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    if sr != FS:
        m = int(round(len(x) * FS / sr))
        pos = np.arange(m) * sr / FS
        x = np.interp(pos, np.arange(len(x)), x).astype(np.float32)
    return x


class RealAudioPool:
    """Random crops from a folder of WAVs (resampled to 3200 Hz). No labels: KL only."""

    def __init__(self, folder: str | Path):
        self.files = sorted(Path(folder).rglob("*.wav"))
        if not self.files:
            raise FileNotFoundError(f"no .wav files under {folder}")
        self.cache: dict[Path, np.ndarray] = {}

    def crop(self, r: np.random.Generator, n: int) -> np.ndarray:
        f = self.files[int(r.integers(0, len(self.files)))]
        if f not in self.cache:
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
            self.cache[f] = read_wav(f)
        x = self.cache[f]
        if len(x) <= n:
            x = np.pad(x, (0, n - len(x)))
            return x.astype(np.float32)
        i = int(r.integers(0, len(x) - n))
        seg = x[i: i + n]
        return (seg / max(np.abs(seg).max(), 1e-9) * 0.9).astype(np.float32)


class CWBatches(IterableDataset):
    """Yields dicts with audio [B, N], targets (concatenated), target_lengths, labeled mask."""

    def __init__(self, batch_size: int, durations: list[float], seed: int = 0,
                 real_dir: str | None = None, real_frac: float = 0.0, empty_prob: float = 0.03):
        self.batch_size = batch_size
        self.durations = durations
        self.seed = seed
        self.real_dir = real_dir
        self.real_frac = real_frac if real_dir else 0.0
        self.empty_prob = empty_prob

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi else 0
        r = np.random.default_rng([self.seed, wid])
        pool = RealAudioPool(self.real_dir) if self.real_frac > 0 else None
        while True:
            dur = float(r.choice(self.durations))
            n = int(dur * FS)
            audio, targets, lengths, labeled, snrs = [], [], [], [], []
            for _ in range(self.batch_size):
                if pool is not None and r.random() < self.real_frac:
                    audio.append(pool.crop(r, n))
                    lengths.append(0)
                    labeled.append(False)
                    snrs.append(float("nan"))
                    continue
                c = synth.make_clip(r, duration=dur, augment=True, empty_prob=self.empty_prob)
                a = c.audio[:n] if len(c.audio) >= n else np.pad(c.audio, (0, n - len(c.audio)))
                audio.append(a)
                ids = synth.encode(c.text)
                targets.extend(ids)
                lengths.append(len(ids))
                labeled.append(True)
                snrs.append(c.snr_db)
            yield {
                "audio": torch.from_numpy(np.stack(audio)),
                "targets": torch.tensor(targets, dtype=torch.long),
                "target_lengths": torch.tensor(lengths, dtype=torch.long),
                "labeled": torch.tensor(labeled, dtype=torch.bool),
                "snr": torch.tensor(snrs, dtype=torch.float32),
            }


def fixed_eval_set(n: int, snrs: list[float], seed: int = 1234, duration: float = 11.5):
    """Deterministic clean-keying clips per SNR (same text/speed across SNRs)."""
    r = np.random.default_rng(seed)
    base = [synth.make_clip(r, duration=duration, snr_db=99.0) for _ in range(n)]
    out = {}
    for snr in snrs:
        rr = np.random.default_rng([seed, int(snr * 10) + 1000])
        clips = []
        for c in base:
            clean = c.audio
            noisy = clean + synth.noise_for_snr(rr, clean, snr)
            clips.append((noisy / np.abs(noisy).max() * 0.9).astype(np.float32))
        out[snr] = (np.stack(clips), [c.text for c in base])
    return out
