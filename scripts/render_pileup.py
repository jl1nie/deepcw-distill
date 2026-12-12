"""Render operating-scene clips (deepcw_distill/pileup.py) to .wav for listening.

    JTDX_ALLCALL7=... python scripts/render_pileup.py --minutes 5 --out-dir ~/pileup_listen

Writes, at 8 kHz 16-bit mono:
  pileup_mix.wav      what the receiver hears (whole passband, fast AGC): the student's input
  pileup_channel.wav  the same, as one skimmer channel on the wanted station (50 Hz, at 800 Hz)
  pileup_alone.wav    the wanted station alone in the same noise: the teacher's input
  pileup_list.txt     per scene: start time, scene type, wanted station, every other station
Scenes are drawn in the training proportions and separated by 1 s of silence.
"""
from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepcw_distill import channel, pileup, synth  # noqa: E402
from deepcw_distill.synth import FS  # noqa: E402

OUT_FS = 8000


def resample(x: np.ndarray) -> np.ndarray:
    """FFT resampling FS -> OUT_FS."""
    n_out = int(round(len(x) * OUT_FS / FS))
    X = np.fft.rfft(x)
    Y = np.zeros(n_out // 2 + 1, complex)
    Y[: len(X)] = X
    return np.fft.irfft(Y, n_out) * (OUT_FS / FS)


def write_wav(path: Path, x: np.ndarray):
    y = resample(x)
    y = np.clip(y / (np.max(np.abs(y)) + 1e-9) * 0.8, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(OUT_FS)
        w.writeframes((y * 32767).astype("<i2").tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    r = np.random.default_rng(a.seed)
    gap = np.zeros(FS, np.float32)
    mix, chan, alone, lines = [], [], [], []
    t = 0.0
    k = 0
    while t < a.minutes * 60:
        c = pileup.make_scene(r, duration=a.duration)
        k += 1
        tgt = next((s for s in c.stations if s.target), None)
        f0 = tgt.f0 if tgt else 700.0
        mix += [c.audio, gap]
        alone += [c.teacher_audio, gap]
        chan += [synth._normalise(channel.channel_view(c.audio, f0, 50.0)), gap]
        lines.append(f"[{int(t // 60)}:{t % 60:04.1f}] #{k} {c.scene}"
                     + (f"  SNR {c.snr_db:+.0f} dB" if tgt else "  (nobody at the receive pitch)"))
        for s in sorted(c.stations, key=lambda s: s.start):
            role = "WANTED " if s.target else ("SAME-F " if s.cochannel else "       ")
            lines.append(f"    {role}{s.f0:6.0f} Hz  {s.snr_db:+5.0f} dB  {s.wpm:4.1f} wpm  {s.chan:8s} "
                         f"start {s.start:4.1f} s  {s.text}")
        if c.text:
            lines.append(f"    label: {c.text}")
        t += a.duration + 1.0
    write_wav(out / "pileup_mix.wav", np.concatenate(mix))
    write_wav(out / "pileup_channel.wav", np.concatenate(chan))
    write_wav(out / "pileup_alone.wav", np.concatenate(alone))
    head = ["Operating-scene corpus (deepcw_distill/pileup.py), %d scenes. SNR: average power at 50 %% duty vs "
            "noise in 2500 Hz (DeepCW's definition). Each scene is 12 s, then 1 s of silence." % k,
            "pileup_mix.wav = receiver audio (student input), pileup_channel.wav = 50 Hz skimmer channel on the "
            "wanted station moved to 800 Hz, pileup_alone.wav = wanted station only (teacher input).", ""]
    (out / "pileup_list.txt").write_text("\n".join(head + lines) + "\n", encoding="utf-8")
    print(f"{k} scenes, {t / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
