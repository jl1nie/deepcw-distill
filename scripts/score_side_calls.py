"""Score the other callers' calls read while we transmit (decode_stream --side, its [round]
lines) against an evaluation corpus's manifest: per scene logs from
scripts/decode_parallel.py --scenes.

Two filters are scored side by side: `old` takes every word of the side text with letters and
digits (the CoreS3's first filter), `new` the calls decode_stream printed (front::SideReader::calls:
callsign shape, every character confident, not cut by the audio's ends). A call shown is right
if some station of the scene sent exactly that call; a caller is found if its call was shown in
the scene at least once (the wanted station of a round included: side reading skips only the
frequency decoded).

  python scripts/score_side_calls.py data/wifi_cq/manifest.json SCENE_LOG_DIR
"""
import argparse
import json
import re
from pathlib import Path

ROUND = re.compile(r'\[round\] \S+ main "(?:[^"\\]|\\.)*" side (.*) calls "(.*)"$')
SIDE = re.compile(r'-?[0-9.]+:-?[0-9.]+:"((?:[^"\\]|\\.)*)"')


def old_calls(text: str) -> list:
    return [w for w in text.split() if 4 <= len(w) <= 12 and any(c.isdigit() for c in w)
            and any(c.isupper() for c in w) and all(c.isalnum() or c == "/" for c in w)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("logs", type=Path)
    a = ap.parse_args()
    m = json.load(open(a.manifest))
    tot = {k: [0, 0, set()] for k in ("old", "new")}   # shown, right, callers found
    callers = set()
    bad = {"old": [], "new": []}
    for sc in m["scenes"]:
        calls = set()
        for t in sc["txs"]:
            w = t["text"].split()
            calls |= {x for x in w if any(c.isdigit() for c in x) and len(x) >= 3 and x not in ("599", "5NN")}
        callers |= {(sc["name"], c) for c in calls}
        p = a.logs / f"{sc['name']}.log"
        for line in open(p):
            r = ROUND.search(line.rstrip())
            if not r:
                continue
            shown = {"old": [c for t in SIDE.findall(r.group(1)) for c in old_calls(t)], "new": r.group(2).split()}
            for k, v in shown.items():
                for c in v:
                    tot[k][0] += 1
                    if c in calls:
                        tot[k][1] += 1
                        tot[k][2].add((sc["name"], c))
                    else:
                        bad[k].append(c)
    print(f"callers (distinct calls sent, all scenes): {len(callers)}")
    for k, (n, ok, found) in tot.items():
        print(f"{k}: shown {n}, right {ok} ({ok / max(n, 1):.0%}), callers found {len(found)} ({len(found) / len(callers):.0%})")
        print("   wrong:", " ".join(bad[k][:30]))


if __name__ == "__main__":
    main()
