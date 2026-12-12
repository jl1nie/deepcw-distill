"""Decoder-level operating-scene benchmark: callsign recall, false calls and CER per scene.

    python scripts/eval_pileup.py --clips 96 \
        --model third_party/deepcw-engine/model.onnx \
        --narrow third_party/deepcw-engine/model_narrow.onnx \
        --model export/st96p.onnx

Each scene clip (deepcw_distill/pileup.py) has the wanted station at 600-800 Hz and the
rest of the passband as interference. Wide models (65 bins, 400-1200 Hz) get the clip as
is; `--narrow` models (DeepCW's 3-bin model) get it with the wanted station shifted to
800 Hz, as a multi-channel front end would do. The teacher is also scored on the wanted
station alone (no interference): its ceiling. One 11.5 s window per clip, greedy CTC,
DeepCW's reference preprocessing (so every model sees what the apps would feed it).

Set JTDX_ALLCALL7 to draw real callsigns, as in training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepcw_distill.channel import analytic, bandpass, channel_view  # noqa: E402
from deepcw_distill.decode import greedy  # noqa: E402
from deepcw_distill.pileup import fixed_pileup_set, score  # noqa: E402
from deepcw_distill.synth import FS, _normalise  # noqa: E402


def shift_to(x: np.ndarray, f_from: float, f_to: float) -> np.ndarray:
    z = analytic(x.astype(np.float64))
    return np.real(z * np.exp(2j * np.pi * (f_to - f_from) * np.arange(len(x)) / FS)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[], help="wide model (.onnx), repeatable")
    ap.add_argument("--narrow", action="append", default=[], help="DeepCW narrow model (.onnx), repeatable")
    ap.add_argument("--engine", default="third_party/deepcw-engine")
    ap.add_argument("--clips", type=int, default=96)
    ap.add_argument("--seed", type=int, default=98765, help="not the training eval set's seed")
    ap.add_argument("--prefilter", default="", help="comma list of band-pass widths (Hz) put before the wide models")
    ap.add_argument("--narrow-err", default="0", help="comma list of steering errors (Hz) for the narrow models")
    ap.add_argument("--bp-err", default="0", help="comma list of tuning errors (Hz) for the prefilter")
    ap.add_argument("--json")
    a = ap.parse_args()

    sys.path.insert(0, str(Path(a.engine) / "examples/python"))
    from decode_morse import audio_to_spectrogram  # noqa: E402

    sets = fixed_pileup_set(a.clips, seed=a.seed)
    runs = [(m, "wide") for m in a.model] + [(m, "narrow") for m in a.narrow]
    sess = {m: ort.InferenceSession(m, providers=["CPUExecutionProvider"]) for m, _ in runs}
    meta = {m: json.load(open(m + ".json")) for m, _ in runs}
    teacher = str(Path(a.engine) / "model.onnx")

    def decode(m, audio):
        out = []
        for x in audio:
            sp = audio_to_spectrogram(x, meta[m])
            out.append(greedy(sess[m].run(None, {"spectrogram": sp})[0][0]))
        return out

    results = {}
    for name, (mix, alone, refs, clips) in sets.items():
        row = {}
        f_t = [next((s.f0 for s in c.stations if s.target), 700.0) for c in clips]
        for m, kind in runs:
            if kind == "narrow":
                for err in [float(e) for e in a.narrow_err.split(",")]:
                    audio = [shift_to(x, f, 800.0 + err) for x, f in zip(mix, f_t)]
                    row[Path(m).name + (f" err{err:+.0f}" if err else "")] = score(decode(m, audio), refs, clips)
                continue
            row[Path(m).name] = score(decode(m, list(mix)), refs, clips)
            for bw in [float(b) for b in a.prefilter.split(",") if b]:
                for err in [float(e) for e in a.bp_err.split(",")]:
                    audio = [_normalise(channel_view(x, f, bw, err)) for x, f in zip(mix, f_t)]
                    row[Path(m).name + f" bp{bw:.0f}" + (f" err{err:+.0f}" if err else "")] = score(decode(m, audio), refs, clips)
            if m == teacher or Path(m).name == "model.onnx":
                row["model.onnx (alone)"] = score(decode(m, list(alone)), refs, clips)
        results[name] = row

    keys = list(next(iter(results.values())).keys())
    w = max(len(k) for k in keys) + 2
    for metric, fmt in [("call", "{:6.1f}"), ("false_calls", "{:6.2f}"), ("cer", "{:6.1f}"), ("chars", "{:6.1f}")]:
        print(f"\n{metric}  (" + {"call": "% of wanted callsigns copied exactly", "false_calls": "callsign-like words not wanted, per clip",
                                   "cer": "% vs the wanted text", "chars": "characters output per clip"}[metric] + ")")
        print(" " * 10 + "".join(f"{k:>{w}s}" for k in keys))
        for name, row in results.items():
            cells = [fmt.format(row[k][metric]) if metric in row[k] else "     -" for k in keys]
            print(f"{name:10s}" + "".join(f"{c:>{w}s}" for c in cells))
    if a.json:
        json.dump(results, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
