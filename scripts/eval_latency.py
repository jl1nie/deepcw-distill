"""How much does a bidirectional model lose when it may only look L seconds ahead?

Each output frame is taken from a window that ends L seconds after it (windows of up to
12 s, re-run every `--hop` s, each normalised on its own like the reference apps), then the
frames are stitched and greedy-decoded. L = inf is the whole clip.

    python scripts/eval_latency.py third_party/deepcw-engine/model.onnx export/st96p.onnx
"""
from __future__ import annotations

import argparse, difflib, json, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepcw_distill import synth  # noqa: E402
from deepcw_distill.decode import greedy  # noqa: E402
from deepcw_distill.synth import FS  # noqa: E402

FR = 0.03   # s per output frame


def cer(refs, hyps):
    e = n = 0
    for a, b in zip(refs, hyps):
        n += len(a)
        e += sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in
                 difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op != "equal")
    return 100 * e / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--engine", default="third_party/deepcw-engine")
    ap.add_argument("--clips", type=int, default=60)
    ap.add_argument("--snrs", default="99,0,-10,-12,-14")
    ap.add_argument("--lookahead", default="0.25,0.5,1,2,inf")
    ap.add_argument("--hop", type=float, default=0.25)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.engine) / "examples/python"))
    from decode_morse import audio_to_spectrogram  # noqa: E402
    so = ort.SessionOptions(); so.intra_op_num_threads = 8
    la = [float(x) for x in a.lookahead.split(",")]
    r = np.random.default_rng(55)
    base = [synth.make_clip(r, duration=11.5, snr_db=99.0) for _ in range(a.clips)]
    print(f"CER % with at most L s of look-ahead (windows re-run every {a.hop} s); L=inf: whole clip")
    print(f"{'model':22s} {'SNR':>5s} " + "".join(f"{'L=' + str(l):>9s}" for l in la))
    for m in a.models:
        s = ort.InferenceSession(m, so, providers=["CPUExecutionProvider"]); meta = json.load(open(m + ".json"))
        run = lambda x: s.run(None, {"spectrogram": audio_to_spectrogram(x, meta)})[0][0]
        for snr in [float(v) for v in a.snrs.split(",")]:
            rr = np.random.default_rng([7, int(snr * 10) + 1000])
            hyps = {l: [] for l in la}
            for c in base:
                x = c.audio + synth.noise_for_snr(rr, c.audio, snr) if snr < 90 else c.audio
                x = (x / np.abs(x).max() * 0.9).astype(np.float32)
                full = run(x)
                T = full.shape[0]
                if np.isinf(la).any():
                    hyps[float("inf")].append(greedy(full))
                fin = [l for l in la if not np.isinf(l)]
                out = {l: np.zeros_like(full) for l in fin}
                filled = {l: 0 for l in fin}
                ends = np.arange(a.hop, len(x) / FS + a.hop, a.hop)
                for t_end in ends:
                    i1 = int(min(t_end, len(x) / FS) * FS)
                    i0 = max(0, i1 - int(12 * FS))
                    lp = run(x[i0:i1])
                    off = round(i0 / FS / FR)
                    for l in fin:
                        upto = min(T, int(round((min(t_end, len(x) / FS) - l) / FR)))   # frames now final
                        if upto > filled[l]:
                            src = lp[filled[l] - off: upto - off] if filled[l] >= off else None
                            if src is not None and len(src) == upto - filled[l]:
                                out[l][filled[l]:upto] = src
                                filled[l] = upto
                for l in fin:                     # the tail (after the audio ends) from the last window
                    if filled[l] < T:
                        out[l][filled[l]:] = lp[filled[l] - off: T - off][: T - filled[l]]
                    hyps[l].append(greedy(out[l]))
            refs = [c.text for c in base]
            print(f"{Path(m).name:22s} {snr:5.0f} " + "".join(f"{cer(refs, hyps[l]):9.2f}" for l in la), flush=True)


if __name__ == "__main__":
    main()
