"""Compare two models on one Wi-Fi eval corpus, transmission by transmission, split by factor.

    python scripts/compare_models.py data/wifi_qso host_s3L2 host_s3conv [--boot 2000]

Both logs (from scripts/eval_wifi_model.sh, <corpus>/<log>.log) are scored on the same wanted
transmissions, so every difference is paired. For each factor value: transmissions, CER of each
model, the difference B - A with a 95% interval from resampling whole scenes (a scene's
transmissions share their conditions, so they are not independent), and calls copied.
An interval that does not include 0 is marked with '*'.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_wifi_eval as sw  # noqa: E402


def factors(scene: dict, tx: dict) -> dict[str, str]:
    c = scene["cond"]
    st = next((s for s in c.get("stations", []) if
               s.get("idx") == tx.get("station")), {})
    snr = tx.get("snr_db", c.get("snr", 0))
    L = tx["t1"] - tx["t0"]
    quirk = [q for q, on in (("chirp", abs(st.get("chirp_hz", 0)) > 0), ("drift", abs(st.get("drift_hz", 0)) > 5),
                             ("hum", st.get("hum", 0) > 0), ("clicks", st.get("clicks", False))) if on]
    return {
        "all": "all",
        "snr": "<-5" if snr < -5 else "-5..0" if snr < 0 else "0..10" if snr < 10 else ">=10",
        "keying": tx.get("keying", "?"),
        "wpm": "<18" if tx["wpm"] < 18 else "18-25" if tx["wpm"] < 25 else ">=25",
        "fading": c.get("fading", "?"),
        "noise": c.get("noise", "?"),
        "agc": c.get("agc", "?"),
        "crowd": str(c.get("crowd", 0)),
        "quirk": "+".join(quirk) if len(quirk) == 1 else ("several" if quirk else "none"),
        "length": "<6 s" if L < 6 else "6-15 s" if L < 15 else ">=15 s",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    d = Path(a.corpus)
    m = json.loads((d / "manifest.json").read_text())
    rows = {}
    for name in (a.a, a.b):
        text, _ = sw.read_log(str(d / f"{name}.log"))
        rows[name] = sw.score(m, text)["rows"]
    txs = [(si, t) for si, sc in enumerate(m["scenes"]) for t in sc["txs"] if t["target"]]
    ra, rb = rows[a.a], rows[a.b]
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for k, (si, t) in enumerate(txs):
        for f, v in factors(m["scenes"][si], t).items():
            groups[(f, v)].append(k)
    rng = np.random.default_rng(0)
    scene_of = np.array([si for si, _ in txs])
    n = np.array([r["n"] for r in ra], float)
    ea = np.array([r["err"] for r in ra], float)
    eb = np.array([r["err"] for r in rb], float)
    ca = np.array([r["calls_ok"] for r in ra], float)
    cb = np.array([r["calls_ok"] for r in rb], float)
    nc = np.array([r["calls"] for r in ra], float)
    print(f"{d}: A = {a.a}, B = {a.b}; {len(txs)} transmissions in {len(m['scenes'])} scenes")
    print(f"{'factor':8s} {'value':10s} {'tx':>4s} {'CER A':>6s} {'CER B':>6s} {'B-A':>6s} {'95% interval':>16s}"
          f" {'calls A':>8s} {'calls B':>8s}")
    last = None
    for (f, v), idx in sorted(groups.items(), key=lambda kv: (kv[0][0] != "all", kv[0])):
        idx = np.array(idx)
        scenes = np.unique(scene_of[idx])
        by_scene = {s: idx[scene_of[idx] == s] for s in scenes}
        diff = 100 * (eb[idx].sum() - ea[idx].sum()) / n[idx].sum()
        boots = []
        for _ in range(a.boot):
            pick = np.concatenate([by_scene[s] for s in rng.choice(scenes, len(scenes))])
            boots.append(100 * (eb[pick].sum() - ea[pick].sum()) / n[pick].sum())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        mark = "*" if lo > 0 or hi < 0 else " "
        if f != last and last is not None:
            print()
        last = f
        print(f"{f:8s} {v:10s} {len(idx):4d} {100 * ea[idx].sum() / n[idx].sum():6.1f} {100 * eb[idx].sum() / n[idx].sum():6.1f}"
              f" {diff:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]{mark} {int(ca[idx].sum()):4d}/{int(nc[idx].sum()):<3d} "
              f"{int(cb[idx].sum()):4d}/{int(nc[idx].sum()):<3d}")


if __name__ == "__main__":
    main()
