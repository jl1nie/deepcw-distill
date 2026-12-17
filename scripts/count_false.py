"""What models read when nothing is there: characters and callsign-like words an hour, by
kind of scene, from decode_stream logs of a corpus made with make_wifi_eval.py --empty
(viewpoint 4 of docs/en/model_family_plan.md).

    python scripts/count_false.py data/wifi_empty host_H0 host_s3L2 ...

A log line `   T [text] "..."` holds the text decoded since the previous line, T being seconds of
audio; its characters are counted in the scene that T falls in (a line can carry a little of
the scene before). Callsign-like words are those pileup.is_call accepts. The interval is
Byar's approximation of the Poisson 95% interval on the count.
"""
import argparse
import ast
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepcw_distill.pileup import is_call  # noqa: E402

LINE = re.compile(r'^\s*([0-9.]+) \[text\] ("(?:[^"\\]|\\.)*")')


def poisson95(k: int) -> tuple[float, float]:
    z = 1.96
    lo = 0.0 if k == 0 else k * (1 - 1 / (9 * k) - z / (3 * math.sqrt(k))) ** 3
    k1 = k + 1
    hi = k1 * (1 - 1 / (9 * k1) + z / (3 * math.sqrt(k1))) ** 3
    return lo, hi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("logs", nargs="+", help="log names in the corpus folder, without .log")
    ap.add_argument("--show", type=int, default=0, help="print up to this many words each model read")
    a = ap.parse_args()
    d = Path(a.corpus)
    m = json.loads((d / "manifest.json").read_text())
    scenes = m["scenes"]
    kind_of = [sc["cond"].get("empty", "?") for sc in scenes]
    hours = defaultdict(float)
    for sc, k in zip(scenes, kind_of):
        hours[k] += sc["dur_s"] / 3600
    kinds = sorted(hours)
    print(f"{d}: {sum(hours.values()) * 60:.0f} min; characters an hour (95% interval), callsign-like words")
    print(f"{'log':22s} " + " ".join(f"{k:>24s}" for k in kinds + ['all']))
    for name in a.logs:
        chars, calls, words = defaultdict(int), defaultdict(int), []
        for line in (d / f"{name}.log").read_text(errors="replace").splitlines():
            mm = LINE.match(line)
            if not mm:
                continue
            t = float(mm.group(1))
            text = ast.literal_eval(mm.group(2)).replace("|", " ")
            i = next((j for j, sc in enumerate(scenes) if sc["offset_s"] <= t < sc["offset_s"] + sc["dur_s"]), len(scenes) - 1)
            k = kind_of[i]
            chars[k] += sum(1 for c in text if c != " ")
            for w in text.split():
                words.append((round(t), k, w))
                calls[k] += is_call(w)
        row = []
        for k in kinds + ["all"]:
            c = sum(chars.values()) if k == "all" else chars[k]
            h = sum(hours.values()) if k == "all" else hours[k]
            n = sum(calls.values()) if k == "all" else calls[k]
            lo, hi = poisson95(c)
            row.append(f"{c / h:7.0f} ({lo / h:5.0f}-{hi / h:5.0f}) {n:3d}")
        print(f"{name:22s} " + " ".join(f"{x:>24s}" for x in row))
        if a.show:
            print("   ", " ".join(f"{k[0]}{t}:{w}" for t, k, w in words[: a.show]))


if __name__ == "__main__":
    main()
