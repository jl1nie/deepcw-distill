"""Run distillcw-cli demos over settings x seeds, reusing earlier runs.

The demo is deterministic for a given binary, settings and seed, so each run's output is
cached under runs/demo_cache/<tag>/ and only missing runs are started. The tag says which
behaviour the binary has: by default the SHA-256 of the binary; pass --tag to reuse runs
across rebuilds that did not change the behaviour of the settings asked for (check with one
seed first).

    python scripts/distillcw_demo_matrix.py --set A="--reliable-first --no-twice" \
        --set B="--conf-first --no-twice --no-late" --callers 10 3 --seeds 10
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import os
import re
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "apps/distillcw/target/release/distillcw-cli"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def run_one(out: Path, args: list[str]) -> None:
    if out.exists():
        return
    env = dict(os.environ, DISTILLCW_CORR="1", OMP_NUM_THREADS="1")
    r = subprocess.run([str(CLI), *args], capture_output=True, text=True, env=env, cwd=CLI.parent)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(r.stdout)
    tmp.rename(out)


def stats(text: str) -> collections.Counter:
    c = collections.Counter()
    m = re.search(r"Stats \{(.*)\}", text)
    if m:
        for k, v in re.findall(r"(\w+): (\d+)", m[1]):
            c[k] += int(v)
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help='NAME="cli options"')
    ap.add_argument("--callers", type=int, nargs="+", default=[10])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0, help="first seed")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 8)
    a = ap.parse_args()
    tag = a.tag or sha(CLI)
    cache = ROOT / "runs/demo_cache" / tag
    cache.mkdir(parents=True, exist_ok=True)
    sets = [s.split("=", 1) for s in a.set]
    todo = []
    for name, opts in sets:
        for n in a.callers:
            for sd in range(a.seed0, a.seed0 + a.seeds):
                args = ["--demo", str(a.minutes), "--seed", str(sd), "--callers", str(n), *shlex.split(opts)]
                key = hashlib.sha256(" ".join(args).encode()).hexdigest()[:16]
                todo.append((name, n, cache / f"{key}.txt", args))
    missing = [t for t in todo if not t[2].exists()]
    print(f"cache {cache}: {len(todo) - len(missing)} of {len(todo)} runs cached, {len(missing)} to run")
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(lambda t: run_one(t[2], t[3]), missing))
    for name, opts in sets:
        for n in a.callers:
            c = collections.Counter()
            busts = []
            for nm, nn, out, _ in todo:
                if nm == name and nn == n:
                    text = out.read_text()
                    c += stats(text)
                    busts += [l for l in text.splitlines() if l.startswith("BUST")]
            h = c["qsos"] * 60 / (a.minutes * a.seeds)
            print(f"{name:<6} {n:2d} at once: QSO/h {h:6.1f}  QSOs {c['qsos']:4d}  busted {c['busts']}  "
                  f"corrections {c['corrections']:3d} (wrong picks {c['wrong_picks']}, needless {c['needless']}, "
                  f"shortcuts {c['shortcuts']})  AGN {c['agn']:3d}  partial {c['partials']}   [{opts}]")
            for b in busts:
                print("    " + b)


if __name__ == "__main__":
    main()
