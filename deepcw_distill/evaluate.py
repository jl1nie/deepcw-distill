"""Compare ONNX models on a fixed synthetic SNR sweep (CER, size, speed).

    python -m deepcw_distill.evaluate third_party/deepcw-engine/model.onnx export/s128x6.onnx
    python -m deepcw_distill.evaluate ... --w1aw data/w1aw/eval.npz --snrs 99,0,-10,-13   # real keying

Uses the reference preprocessing from deepcw-engine so results are comparable
with how the apps feed the model. One 11.5 s window per clip, greedy CTC.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .data import fixed_eval_set
from .decode import cer, greedy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--engine", default="third_party/deepcw-engine")
    ap.add_argument("--clips", type=int, help="clips per SNR (default 80 synthetic, all W1AW)")
    ap.add_argument("--w1aw", help="use this W1AW eval set (.npz) instead of synthetic clips; SNR 99 = clean")
    ap.add_argument("--w1aw-min-wpm", type=float, default=12.0, help="skip slower (Farnsworth practice) runs")
    ap.add_argument("--snrs", default="99,30,20,10,0,-8,-10,-12,-13,-14,-15,-16")
    ap.add_argument("--peak-floor", type=float, default=1e-3,
                    help="NOISE_LEVEL_MIN_RELATIVE_TO_PEAK in the reference preprocessing (0.001 = as shipped)")
    ap.add_argument("--json", help="also write results here")
    a = ap.parse_args()

    sys.path.insert(0, str(Path(a.engine) / "examples/python"))
    import decode_morse  # noqa: E402
    from decode_morse import audio_to_spectrogram  # noqa: E402
    decode_morse.NOISE_LEVEL_MIN_RELATIVE_TO_PEAK = a.peak_floor
    meta = json.load(open(Path(a.engine) / "model.onnx.json"))

    snrs = [float(s) for s in a.snrs.split(",")]
    if a.w1aw:
        from .w1aw import load_eval
        data = load_eval(a.w1aw, snrs, max_clips=a.clips, wpm=(a.w1aw_min_wpm, 1000.0))
    else:
        data = fixed_eval_set(a.clips or 80, snrs)
    n_clips = len(next(iter(data.values()))[1])
    sess = {m: ort.InferenceSession(m, providers=["CPUExecutionProvider"]) for m in a.models}
    res = {m: {} for m in a.models}
    secs = {m: 0.0 for m in a.models}
    for snr in snrs:
        audio, refs = data[snr]
        specs = [audio_to_spectrogram(x, meta) for x in audio]
        for m, s in sess.items():
            hyps = []
            for sp in specs:
                t0 = time.perf_counter()
                lp = s.run(None, {"spectrogram": sp})[0][0]
                secs[m] += time.perf_counter() - t0
                hyps.append(greedy(lp))
            res[m][snr] = cer(hyps, refs)

    names = [Path(m).name for m in a.models]
    print("| SNR | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for snr in snrs:
        print(f"| {snr:g} dB | " + " | ".join(f"{res[m][snr]:.2f}%" for m in a.models) + " |")
    print("| size | " + " | ".join(f"{os.path.getsize(m) / 1e6:.2f} MB" for m in a.models) + " |")
    print("| ms/clip (CPU) | " + " | ".join(f"{1000 * secs[m] / (n_clips * len(snrs)):.1f}" for m in a.models) + " |")
    if a.json:
        json.dump({"cer": res, "ms_per_clip": {m: 1000 * secs[m] / (n_clips * len(snrs)) for m in a.models}},
                  open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
