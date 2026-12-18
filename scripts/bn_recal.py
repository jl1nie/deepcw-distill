"""Does BatchNorm recalibration fix the eval swings? Evaluate a checkpoint as saved and after
re-estimating its BN statistics on training batches; optionally write the recalibrated
checkpoint.

    python scripts/bn_recal.py runs/st96/best.pt [--out runs/st96/best_bn.pt]
    python scripts/bn_recal.py runs/s1_flt/best.pt --mix s3 --out models/s3/s1b/best.pt --no-eval

`--mix s3` re-estimates on the CoreS3 models' training mix (S1's B recipe, runs/train_flt.sh:
scenes, channel view, 36 s long clips with carriers, fading and flutter), 100 batches, seed 777:
how models/s3/s1b was made (results.md 2026-12-18). train.py now does this at every eval
(`--bn-recal`).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepcw_distill import synth  # noqa: E402
from deepcw_distill.data import CWBatches, fixed_eval_set  # noqa: E402
from deepcw_distill.export import load_checkpoint  # noqa: E402
from deepcw_distill.train import evaluate, recalibrate_bn  # noqa: E402
from deepcw_distill.w1aw import load_eval  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out")
    ap.add_argument("--batches", type=int, default=None, help="default 50, with --mix s3 100")
    ap.add_argument("--mix", choices=["plain", "s3"], default="plain")
    ap.add_argument("--no-eval", action="store_true", help="only write --out")
    ap.add_argument("--pileup-frac", type=float, default=0.0, help="recalibration data: share of pileup clips")
    ap.add_argument("--clips", type=int, default=64)
    ap.add_argument("--strong-clips", type=int, default=300)
    ap.add_argument("--w1aw", default="data/w1aw/eval.npz")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.batches = a.batches or (100 if a.mix == "s3" else 50)
    m0 = load_checkpoint(a.checkpoint).to(dev)
    m1 = copy.deepcopy(m0)
    if a.mix == "s3":
        synth.USE_PROSIGN_TOKENS = m0.cfg.num_classes == 46
        batches = iter(CWBatches(64, [8.0, 12.0, 12.0], seed=777, pileup_frac=0.25, channel_bp=1.0,
                                 channel_err=22.0, channel_synth=0.9, long_frac=0.3, long_dur=36.0,
                                 long_carrier=0.5, long_fading=0.5, long_flutter=0.1, scene_mix="s3",
                                 channel_bw=(40.0, 70.0)))
    else:
        synth.RUN_TOGETHER = {}      # as before --mix: the batches too
        batches = iter(CWBatches(64, [4.0, 8.0, 12.0], seed=4242, pileup_frac=a.pileup_frac))
    nbn = recalibrate_bn(m1, batches, dev, n=a.batches)
    print(f"{a.checkpoint}: {nbn} BatchNorm layers recalibrated on {a.batches} batches ({a.mix} mix)")
    if a.out:
        ck = torch.load(a.checkpoint, map_location="cpu")
        ck["ema"] = {k: v.cpu() for k, v in m1.state_dict().items()}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(ck, a.out)
        print("wrote", a.out)
    if a.no_eval:
        return
    synth.RUN_TOGETHER = {}          # keep the eval sets comparable with earlier logs
    sets = {"synth": fixed_eval_set(a.clips, [99.0, 30.0, 10.0, -10.0, -12.0, -14.0, -16.0]),
            "strong20": fixed_eval_set(a.strong_clips, [20.0], seed=777)}
    if a.w1aw and Path(a.w1aw).exists():
        sets["w1aw"] = load_eval(a.w1aw, [99.0, -13.0])
    for name, m in [("as saved", m0), ("BN recalibrated", m1)]:
        row = {k: {f"{s:g}": round(v, 2) for s, v in evaluate(m, es, dev, None).items()} for k, es in sets.items()}
        print(f"  {name:16s} " + json.dumps(row))


if __name__ == "__main__":
    main()
