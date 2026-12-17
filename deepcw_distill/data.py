"""Batch generators: on-the-fly synthetic CW, plus optional unlabeled real audio."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from . import channel, pileup, synth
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
                 real_dir: str | None = None, real_frac: float = 0.0, empty_prob: float = 0.03,
                 pileup_frac: float = 0.0, channel_bp: float = 0.8, channel_err: float = 22.0,
                 channel_synth: float = 0.0, long_frac: float = 0.0, long_dur: float = 36.0, long_carrier: float = 0.0, long_fading: float = 0.0, long_flutter: float = 0.0, long_repeat: float = 0.0,
                 zerobeat_frac: float = 0.0, scene_mix: str = "skimmer",
                 channel_bw: tuple[float, float] = (40.0, 100.0)):
        self.batch_size = batch_size
        self.durations = durations
        self.seed = seed
        self.real_dir = real_dir
        self.real_frac = real_frac if real_dir else 0.0
        self.empty_prob = empty_prob
        # Fraction of operating-scene clips (pileup.py). They carry a separate teacher input
        # (the wanted station alone), so batches then also hold "teacher_audio".
        self.pileup_frac = pileup_frac
        self.zerobeat_frac = zerobeat_frac   # of those, DX pileups at zero beat (pileup._make_zerobeat)
        self.channel_err = channel_err   # Hz, tuning error range of the skimmer channel view
        self.channel_bp = channel_bp     # pileup clips: skimmer channel view, else a 500 Hz rig filter
        self.channel_synth = channel_synth   # ordinary clips: share seen through a skimmer channel
        # Share of batches made of long channel recordings (synth.make_long_clip): transmissions
        # with seconds of noise between them, for streaming students. Flagged "long" (CTC only).
        self.long_frac = long_frac
        self.long_dur = long_dur
        self.long_carrier = long_carrier   # synth.make_long_clip's carrier_p
        self.long_fading = long_fading     # synth.make_long_clip's fading_p
        self.long_flutter = long_flutter   # synth.make_long_clip's flutter_p
        self.long_repeat = long_repeat     # synth.make_long_clip's repeat_p
        self.scene_mix = pileup.SCENE_MIXES[scene_mix]   # which operating scenes (pileup.py)
        self.channel_bw = channel_bw                      # the channel view's width range, Hz

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi else 0
        r = np.random.default_rng([self.seed, wid])
        pool = RealAudioPool(self.real_dir) if self.real_frac > 0 else None
        while True:
            is_long = bool(self.long_frac and r.random() < self.long_frac)
            dur = self.long_dur if is_long else float(r.choice(self.durations))
            n = int(dur * FS)
            audio, t_audio, targets, lengths, labeled, snrs, is_pile, skips = [], [], [], [], [], [], [], []
            no_kd = []     # indices of clips the teacher can't be asked about (masked zero beat)
            for _ in range(self.batch_size):
                if is_long:
                    c = synth.make_long_clip(r, dur, self.long_carrier, self.long_fading, self.long_flutter, self.long_repeat)
                    a = c.audio
                    if self.channel_synth and r.random() < self.channel_synth:
                        err = float(r.normal(0, 4) if r.random() < 0.5 else r.uniform(-self.channel_err, self.channel_err))
                        a = synth._normalise(channel.channel_view(a, c.f0, float(r.uniform(*self.channel_bw)), err))
                    audio.append(a)
                    t_audio.append(a)
                    is_pile.append(False)
                elif pool is not None and r.random() < self.real_frac:
                    audio.append(pool.crop(r, n))
                    t_audio.append(audio[-1])
                    lengths.append(0)
                    labeled.append(False)
                    snrs.append(float("nan"))
                    is_pile.append(False)
                    skips.append([])
                    continue
                elif self.pileup_frac and r.random() < self.pileup_frac:
                    zb = self.zerobeat_frac and r.random() < self.zerobeat_frac
                    c = pileup.make_scene(r, duration=dur, scene="zerobeat" if zb else None, mix=self.scene_mix)
                    a, ta = c.audio[:n], c.teacher_audio[:n]
                    f0 = next((s.f0 for s in c.stations if s.target), 700.0)
                    if r.random() < self.channel_bp:
                        # a skimmer channel: 40-100 Hz filter, station pulled to DeepCW's 800 Hz,
                        # with the detector/AFC tuning error
                        # (half the time accurate, as a good front end; else anywhere within
                        # +/- channel_err, which a 50 Hz channel still passes)
                        err = float(r.normal(0, 4) if r.random() < 0.5 else r.uniform(-self.channel_err, self.channel_err))
                        bw = float(r.uniform(*self.channel_bw))
                        a, ta = channel.channel_view(a, f0, bw, err), channel.channel_view(ta, f0, bw, err)
                    else:
                        # a rig's ~500 Hz CW filter, roughly centred by the operator; pitch untouched
                        fc, bw = f0 + float(r.normal(0, 30)), float(r.uniform(400, 600))
                        a, ta = channel.bandpass(a, fc, bw), channel.bandpass(ta, fc, bw)
                    a, ta = synth._normalise(a), synth._normalise(ta)   # filtered audio is quiet
                    audio.append(a)
                    t_audio.append(ta)
                    is_pile.append(True)
                    if c.masked:
                        no_kd.append(len(audio) - 1)
                else:
                    c = synth.make_clip(r, duration=dur, augment=True, empty_prob=self.empty_prob)
                    a = c.audio[:n] if len(c.audio) >= n else np.pad(c.audio, (0, n - len(c.audio)))
                    if self.channel_synth and r.random() < self.channel_synth:
                        # a single station through the skimmer channel (AFC + FIR), as in a QSO:
                        # without these the model only ever saw channel views of pileups
                        err = float(r.normal(0, 4) if r.random() < 0.5 else r.uniform(-self.channel_err, self.channel_err))
                        a = synth._normalise(channel.channel_view(a, c.f0, float(r.uniform(*self.channel_bw)), err))
                    audio.append(a)
                    t_audio.append(a)
                    is_pile.append(False)
                skips.append([sp for sp in c.kd_skip if sp[0] < dur])
                ids = synth.encode(c.text)
                targets.extend(ids)
                lengths.append(len(ids))
                labeled.append(True)
                snrs.append(c.snr_db)
            b = {
                "audio": torch.from_numpy(np.stack(audio)),
                "targets": torch.tensor(targets, dtype=torch.long),
                "target_lengths": torch.tensor(lengths, dtype=torch.long),
                "labeled": torch.tensor(labeled, dtype=torch.bool),
                "snr": torch.tensor(snrs, dtype=torch.float32),
                "pileup": torch.tensor(is_pile, dtype=torch.bool),
                "no_kd": torch.tensor([i in no_kd for i in range(len(audio))], dtype=torch.bool),
                "long": torch.tensor(is_long),
            }
            k = max(1, max(len(s) for s in skips))
            sk = np.full((len(skips), k, 2), -1.0, np.float32)
            for i, s in enumerate(skips):
                if s:
                    sk[i, :len(s)] = s
            b["kd_skip"] = torch.from_numpy(sk)
            if self.pileup_frac:
                b["teacher_audio"] = torch.from_numpy(np.stack(t_audio))
            yield b


def fixed_eval_set(n: int, snrs: list[float], seed: int = 1234, duration: float = 11.5,
                   wpm: tuple[float, float] | None = None, texts=None, prosigns: bool = False):
    """Deterministic clean-keying clips per SNR (same text/speed across SNRs).

    By default prosign words are kept out (so strong-signal CER measures gaps and letters,
    not prosign handling); `prosigns=True` keys them run-together as on the air. `texts`
    (callable r -> list of words) fixes the content; `wpm` draws the speed from a range."""
    r = np.random.default_rng(seed)
    saved = synth.RUN_TOGETHER
    synth.RUN_TOGETHER = saved if prosigns else {}
    base = []
    try:
        while len(base) < n:
            w = None if wpm is None else float(r.uniform(*wpm))
            c = synth.make_clip(r, duration=duration, snr_db=99.0, wpm=w, words=texts(r) if texts else None)
            if not prosigns and any(x in saved for x in c.text.split()):
                continue
            base.append(c)
    finally:
        synth.RUN_TOGETHER = saved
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
