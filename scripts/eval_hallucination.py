"""Does a model copy what is not there? False output on noise, and confidence near threshold.

    python scripts/eval_hallucination.py third_party/deepcw-engine/model.onnx export/st96.onnx

1. Noise only (no signal): white noise, white noise + QRN, and white noise through a fast AGC.
   Reports characters and callsign-like words output per minute, and how many of those
   characters had a posterior >= 0.9 (what a confidence gate would let through).
2. Signals from -10 to -20 dB: every output character is aligned to the reference
   (difflib) and marked right or wrong; reports CER, the share of output that is
   insertions, and the error rate among characters with posterior >= 0.9.

One 11.5 s window per clip, DeepCW's reference preprocessing, greedy CTC.
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepcw_distill import channel, synth  # noqa: E402
from deepcw_distill.pileup import is_call  # noqa: E402
from deepcw_distill.synth import BLANK, CHARS, FS  # noqa: E402

DUR = 11.5


def chars_with_prob(lp: np.ndarray) -> list[tuple[str, float]]:
    """Greedy CTC with the peak posterior of each emitted symbol (spaces collapsed)."""
    p = np.exp(lp)
    ids = lp.argmax(-1)
    out, prev, cur = [], -1, None
    for t, i in enumerate(ids):
        i = int(i)
        if i != prev and i != BLANK:
            cur = [CHARS[i], float(p[t, i])]
            out.append(cur)
        elif i == prev and i != BLANK and cur is not None:
            cur[1] = max(cur[1], float(p[t, i]))
        prev = i
    res = []
    for c, q in out:                      # collapse runs of spaces, strip ends
        if c == " " and (not res or res[-1][0] == " "):
            continue
        res.append((c, q))
    while res and res[-1][0] == " ":
        res.pop()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--engine", default="third_party/deepcw-engine")
    ap.add_argument("--clips", type=int, default=100)
    ap.add_argument("--snrs", default="-10,-12,-14,-15,-16,-17,-18,-20")
    ap.add_argument("--theta", type=float, default=0.9)
    ap.add_argument("--json")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.engine) / "examples/python"))
    from decode_morse import audio_to_spectrogram  # noqa: E402

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = {m: ort.InferenceSession(m, so, providers=["CPUExecutionProvider"]) for m in a.models}
    meta = {m: json.load(open(m + ".json")) for m in a.models}

    def run(m, x):
        sp = audio_to_spectrogram(x, meta[m])
        return chars_with_prob(sess[m].run(None, {"spectrogram": sp})[0][0])

    n = int(DUR * FS)
    r = np.random.default_rng(2468)
    noise_sets = {}
    for kind in ["awgn", "awgn+qrn", "awgn+agc"]:
        xs = []
        for _ in range(a.clips):
            x = r.standard_normal(n).astype(np.float32)
            if kind == "awgn+qrn":
                x = x + synth.qrn(r, n, 1.0)
            if kind == "awgn+agc":
                x = channel.fast_agc(x, r, float(r.uniform(3, 8)), float(r.uniform(1, 4)), float(r.uniform(50, 300)))
            xs.append(synth._normalise(x))
        noise_sets[kind] = xs
    sig_sets = {}
    for snr in [float(s) for s in a.snrs.split(",")]:
        clips = [synth.make_clip(r, duration=DUR, snr_db=snr, wpm=float(r.choice([15, 20, 25, 30]))) for _ in range(a.clips)]
        sig_sets[snr] = [(c.audio, c.text) for c in clips]

    res = {}
    names = {m: Path(m).name for m in a.models}
    print(f"\n1) noise only: per minute of audio  (chars / chars with p>={a.theta} / callsign-like words)")
    print(f"{'':10s}" + "".join(f"{names[m]:>30s}" for m in a.models))
    for kind, xs in noise_sets.items():
        cells = []
        for m in a.models:
            outs = [run(m, x) for x in xs]
            mins = len(xs) * DUR / 60
            ch = sum(sum(c != " " for c, _ in o) for o in outs) / mins
            hi = sum(sum(c != " " and q >= a.theta for c, q in o) for o in outs) / mins
            calls = sum(sum(is_call(w) for w in "".join(c for c, _ in o).split()) for o in outs) / mins
            res.setdefault(names[m], {})[kind] = dict(chars_per_min=ch, hi_conf_chars_per_min=hi, calls_per_min=calls)
            cells.append(f"{ch:6.1f} / {hi:5.1f} / {calls:4.2f}")
        print(f"{kind:10s}" + "".join(f"{c:>30s}" for c in cells))

    print(f"\n2) signals: CER % / insertions as % of output / error % among chars with p>={a.theta} / share of chars with p>={a.theta}")
    print(f"{'SNR':>6s}    " + "".join(f"{names[m]:>36s}" for m in a.models))
    for snr, items in sig_sets.items():
        cells = []
        for m in a.models:
            err = ref_len = ins = out_n = hi_n = hi_bad = 0
            for x, ref in items:
                o = [(c, q) for c, q in run(m, x)]
                hyp = "".join(c for c, _ in o)
                sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
                good = np.zeros(len(hyp), bool)
                for blk in sm.get_matching_blocks():
                    good[blk.b:blk.b + blk.size] = True
                for op, i1, i2, j1, j2 in sm.get_opcodes():
                    if op == "replace":
                        err += max(i2 - i1, j2 - j1)
                    elif op == "delete":
                        err += i2 - i1
                    elif op == "insert":
                        err += j2 - j1
                        ins += sum(hyp[k] != " " for k in range(j1, j2))
                ref_len += len(ref)
                for k, (c, q) in enumerate(o):
                    if c == " ":
                        continue
                    out_n += 1
                    if q >= a.theta:
                        hi_n += 1
                        hi_bad += int(not good[k])
            d = dict(cer=100 * err / max(ref_len, 1), ins_pct=100 * ins / max(out_n, 1),
                     hi_err_pct=100 * hi_bad / max(hi_n, 1), hi_share=100 * hi_n / max(out_n, 1))
            res.setdefault(names[m], {})[f"snr{snr:+.0f}"] = d
            cells.append(f"{d['cer']:6.1f} / {d['ins_pct']:5.1f} / {d['hi_err_pct']:5.1f} / {d['hi_share']:5.1f}")
        print(f"{snr:6.0f}    " + "".join(f"{c:>36s}" for c in cells))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
