"""Demo clips for the CoreS3 (embedded/cores3/clips/*.i16, 3200 Hz int16), built with the
training data's own generators (pileup._render: keying, Watterson channel; synth.qsb; a fast
AGC), so they sound like what the model was taught on, and checked with the streaming ONNX.

  40m: a domestic QSO at +3 dB with QSB and two other stations in the passband
  15m: a DX station at -10 dB with QSB, nobody else

The receiver is tuned so the wanted station sits at 700 Hz, as an operator would."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepcw_distill import channel, synth  # noqa: E402
from deepcw_distill.pileup import Station, _render  # noqa: E402
from deepcw_distill.synth import FS  # noqa: E402

SCENES = {
    "40m": dict(dur=26.0, seed=40, stations=[
        # wanted: a JA station answering, +3 dB, slow QSB
        Station("JA1ABC DE JH3XYZ GM TNX FER CALL UR 599 599 QTH OSAKA OSAKA BK", 700.0, 0.8, 24.0, 3.0, "awgn", target=True),
        # QRM: a strong CQ 180 Hz up, a weaker one 270 Hz down (both inside the 400-1200 Hz band)
        Station("CQ CQ CQ DE JA6QRM JA6QRM K   CQ CQ DE JA6QRM K", 880.0, 2.5, 28.0, 6.0, "moderate"),
        Station("JE1AAA DE JR2BBB R TU 73 SK", 430.0, 6.0, 18.0, 0.0, "moderate"),
    ], qsb=(0.6, 6.0)),
    "15m": dict(dur=24.0, seed=15, stations=[
        Station("CQ CQ DE VP8ABC VP8ABC VP8ABC K", 700.0, 1.0, 22.0, -10.0, "awgn", target=True),
    ], qsb=(0.7, 8.0)),
}


def qsb(n: int, depth: float, period: float, r: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / FS
    return (1.0 - depth * 0.5 * (1 + np.sin(2 * np.pi * t / period + r.random() * 6.28))).astype(np.float32)


def build(name: str) -> tuple[np.ndarray, str]:
    sc = SCENES[name]
    r = np.random.default_rng(sc["seed"])
    n = int(sc["dur"] * FS)
    mix = r.standard_normal(n).astype(np.float32)
    label = ""
    for st in sc["stations"]:
        sig, txt = _render(r, st, n, fit=st.target)
        if st.target:
            d, p = sc["qsb"]
            # QSB keeps the average level: scale so the mean gain is 1
            g = qsb(n, d, p, r)
            sig = sig * g / g.mean()
            label = txt
        mix += sig
    mix = channel.fast_agc(mix, r, 5.0, 2.0, 150.0)
    return synth._normalise(mix), label


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="embedded/cores3/clips")
    ap.add_argument("--model", default="export/st120la_stream.onnx")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from stream_decode import StreamingDecoder
    for name in SCENES:
        audio, label = build(name)
        out = Path(a.out) / f"{name}.i16"
        out.parent.mkdir(parents=True, exist_ok=True)
        (np.clip(audio, -1, 1) * 32767).astype("<i2").tofile(out)
        d = StreamingDecoder(a.model)
        d.push(np.concatenate([audio, np.zeros(int(1.5 * FS), np.float32)]))
        d.flush()
        print(f"{name}: {len(audio) / FS:.1f} s -> {out}\n  sent:    {label}\n  decoded: {d.result()}")


if __name__ == "__main__":
    main()
