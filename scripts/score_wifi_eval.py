"""Score decoded text from the Wi-Fi evaluation stream (scripts/make_wifi_eval.py) against its
manifest: the CoreS3's serial log, or a host run (scripts/decode_wifi_eval.py,
embedded/tiny/examples/decode_stream.rs), all of which write `[text] "..."` lines.

The decoded text and the wanted station's transmissions, each joined in order, are aligned
character by character (spaces left out: word spacing is scored apart). Each transmission
gets the errors that fall inside it; text the decoder wrote outside every transmission
(before one starts, between them, in noise) is counted as extra.

  python scripts/score_wifi_eval.py data/wifi_eval/manifest.json cores3.log
  python scripts/score_wifi_eval.py data/wifi_eval/manifest.json cores3.log host_float.log --json out.json

With several logs, the table puts them side by side (the first is the reference for nothing;
compare columns: device against host shows what the board adds, int8 and lag and lock)."""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepcw_distill.pileup import is_call  # noqa: E402

TEXT_RE = re.compile(r'\[text\] ("(?:[^"\\]|\\.)*")')
BEHIND_RE = re.compile(r"behind ([0-9.]+) s, at most ([0-9.]+)")
OLD_LOGS_BEFORE = 1797260400.0  # 2026-12-15 00:00 JST: logs from then on write new lines as '|'


def read_log(path: str) -> tuple[str, list[float]]:
    """The decoded text (new lines, '|' in the log, become spaces) and every 'behind' figure."""
    parts, behind = [], []
    for line in Path(path).read_text(errors="replace").splitlines():
        m = TEXT_RE.search(line)
        if m:
            parts.append(ast.literal_eval(m.group(1)))
        b = BEHIND_RE.search(line)
        if b:
            behind.append(float(b.group(1)))
    # a new line is '|' in the log ('/' in logs before 2026-12-15, which loses the '/' of
    # portable calls: K8ENU/M scored as K8ENU M). A new log of scenes without new lines (the
    # strong corpus) has no '|' either, so the old reading is kept only for files written
    # before that day.
    j = "".join(parts)
    old = "|" not in j and Path(path).stat().st_mtime < OLD_LOGS_BEFORE
    return " ".join(j.replace("/", " ").split() if old else j.replace("|", " ").split()), behind


def align(ref: str, hyp: str) -> list[tuple[str, int, int]]:
    """Levenshtein alignment: a list of (op, i_ref, j_hyp), op in = s d i."""
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), np.int32)
    D[0] = np.arange(m + 1)
    h = np.frombuffer(hyp.encode("latin-1", "replace"), np.uint8)
    ar = np.arange(m + 1)
    for i in range(1, n + 1):
        cost = (h != ord(ref[i - 1])).astype(np.int32)
        c = np.empty(m + 1, np.int32)
        c[0] = i
        c[1:] = np.minimum(D[i - 1, 1:] + 1, D[i - 1, :-1] + cost)
        # insertions along the row: D[i, j] = min_k<=j c[k] + (j - k)
        D[i] = np.minimum.accumulate(c - ar) + ar
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "s", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            ops.append(("d", i - 1, j))
            i -= 1
        else:
            ops.append(("i", i, j - 1))
            j -= 1
    return ops[::-1]


def score(manifest: dict, hyp_text: str) -> dict:
    txs = []
    for si, sc in enumerate(manifest["scenes"]):
        for t in sc["txs"]:
            if t["target"]:
                txs.append(dict(t, scene=si))
    # truth without spaces, with the transmission each character belongs to
    ref_chars, owner, first = [], [], set()
    call_spans: list[list[tuple[int, int]]] = []   # per transmission: each callsign's [start, end) in ref
    for k, t in enumerate(txs):
        s = t["text"].replace(" ", "")
        first.add(len(ref_chars))
        spans, p = [], len(ref_chars)
        for w in t["text"].split():
            if is_call(w):
                spans.append((p, p + len(w)))
            p += len(w)
        call_spans.append(spans)
        ref_chars += list(s)
        owner += [k] * len(s)
    ref = "".join(ref_chars)
    hyp = hyp_text.replace(" ", "")
    ops = align(ref, hyp) if ref else [("i", 0, j) for j in range(len(hyp))]
    err = np.zeros(len(txs))
    got = [[] for _ in txs]
    extra = defaultdict(int)       # scene -> characters written outside any transmission
    wrong = np.zeros(len(ref) + 1, bool)       # reference character substituted or dropped
    inserted = np.zeros(len(ref) + 1, bool)    # a character inserted before this one
    for op, i, j in ops:
        if op in "sd":
            wrong[i] = True
        elif op == "i":
            inserted[i] = True
    for op, i, j in ops:
        if op == "i":
            # inside a transmission (not before its first character): its own error
            if i < len(ref) and i not in first:
                err[owner[i]] += 1
                got[owner[i]].append(hyp[j])
            else:
                k = owner[i] if i < len(ref) else len(txs) - 1
                extra[txs[k]["scene"] if txs else 0] += 1
        else:
            if op != "=":
                err[owner[i]] += 1
            if op != "d":
                got[owner[i]].append(hyp[j])
    rows = []
    for k, t in enumerate(txs):
        n_ref = len(t["text"].replace(" ", ""))
        g = "".join(got[k])
        # each time a callsign is sent it counts once, right only if that copy has no error
        # (a call sent twice is not right because one of the two copies is)
        spans = call_spans[k]
        ok = sum(not wrong[a:b].any() and not inserted[a + 1:b].any() for a, b in spans)
        rows.append(dict(scene=t["scene"], t0=t["t0"], n=n_ref, err=int(err[k]), cer=err[k] / max(n_ref, 1),
                         missed=len(g) < 0.2 * n_ref, calls=len(spans), calls_ok=int(ok)))
    return {"rows": rows, "extra": dict(extra), "chars_hyp": len(hyp), "chars_ref": len(ref)}


def summarise(manifest: dict, s: dict) -> list[dict]:
    out = []
    for si, sc in enumerate(manifest["scenes"]):
        rr = [r for r in s["rows"] if r["scene"] == si]
        n = sum(r["n"] for r in rr)
        out.append(dict(name=sc["name"], n=n, cer=sum(r["err"] for r in rr) / max(n, 1),
                        missed=sum(r["missed"] for r in rr), txs=len(rr),
                        calls=sum(r["calls"] for r in rr), calls_ok=sum(r["calls_ok"] for r in rr),
                        extra=s["extra"].get(si, 0)))
    return out


def by_factor(manifest: dict, summ: list[dict]) -> dict:
    """Scenes drawn at random, grouped by each factor's value (the sweep is its own table)."""
    acc: dict = defaultdict(lambda: [0, 0.0])
    for sc, r in zip(manifest["scenes"], summ):
        if not sc["name"].startswith(("random", "hard")):
            continue
        for k in ("agc", "fading", "keying", "noise", "qrm", "filter", "start", "detune", "crowd", "partner", "carriers"):
            if k not in sc["cond"]:
                continue
            a = acc[(k, str(sc["cond"][k]))]
            a[0] += r["n"]
            a[1] += r["cer"] * r["n"]
        b = "snr<-6" if sc["cond"]["snr"] < -6 else "snr<0" if sc["cond"]["snr"] < 0 else "snr<10" if sc["cond"]["snr"] < 10 else "snr>=10"
        acc[("snr", b)][0] += r["n"]
        acc[("snr", b)][1] += r["cer"] * r["n"]
    return {f"{k}={v}": a[1] / max(a[0], 1) for (k, v), a in sorted(acc.items())}


def by_start(manifest: dict, rows: list[dict]) -> dict:
    """CER of the first transmission heard after a change against the rest: after the dial
    stops (tuning scenes: `tuned` periods) and after our own transmission (CQ scenes: `tx`).
    These are where a decoder starts in the middle of things."""
    acc: dict = defaultdict(lambda: [0, 0])
    for sc_i, sc in enumerate(manifest["scenes"]):
        rr = sorted((r for r in rows if r["scene"] == sc_i), key=lambda r: r["t0"])
        tuned = sc["cond"].get("tuned") if isinstance(sc.get("cond"), dict) else None
        ours = sc.get("tx")
        if tuned:
            seen = set()
            for r in rr:
                k = next((i for i, (_, a, b) in enumerate(tuned) if a - 0.01 <= r["t0"] <= b), None)
                key = "dial: first after the dial stops" if k is not None and tuned[k][1] > 0.31 and k not in seen \
                    else "dial: later"
                if k is not None:
                    seen.add(k)
                acc[key][0] += r["err"]; acc[key][1] += r["n"]
        if ours:
            prev_end = None
            for r in rr:
                ends = [b for a, b in ours if b <= r["t0"]]
                end = max(ends) if ends else None
                key = "our TX: first after it" if end is not None and end != prev_end else "our TX: later"
                prev_end = end
                acc[key][0] += r["err"]; acc[key][1] += r["n"]
    return {k: (e / max(n, 1), n) for k, (e, n) in sorted(acc.items())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("logs", nargs="+", help="logs with [text] lines (device serial capture or host runs)")
    ap.add_argument("--json", help="write every figure here")
    ap.add_argument("--by-set", action="store_true",
                    help="one row per scene \"set\" (folders from scripts/make_cross_eval.py), not per scene")
    a = ap.parse_args()
    man = json.loads(Path(a.manifest).read_text())
    results = []
    for p in a.logs:
        text, behind = read_log(p)
        s = score(man, text)
        summ = summarise(man, s)
        results.append(dict(log=p, behind_max=max(behind) if behind else None, behind_last=behind[-1] if behind else None,
                            scenes=summ, factors=by_factor(man, summ), rows=s["rows"], starts=by_start(man, s["rows"])))
    names = [Path(r["log"]).name[:18] for r in results]
    print(f"{'scene':22s}" + "".join(f"{n:>26s}" for n in names))
    print(f"{'':22s}" + "".join(f"{'CER%  miss  calls  extra':>26s}" for _ in names))
    groups: dict = {}
    for i, sc in enumerate(man["scenes"]):
        groups.setdefault(sc.get("set", sc["name"]) if a.by_set else sc["name"], []).append(i)
    for name, idx in groups.items():
        line = f"{name:22s}"
        for r in results:
            xs = [r["scenes"][i] for i in idx]
            n = sum(x["n"] for x in xs)
            cer = sum(x["cer"] * x["n"] for x in xs) / max(n, 1)
            k = {f: sum(x[f] for x in xs) for f in ("missed", "txs", "calls_ok", "calls", "extra")}
            line += f"{100 * cer:9.1f}{k['missed']:3d}/{k['txs']:<2d}{k['calls_ok']:4d}/{k['calls']:<3d}{k['extra']:5d}"
        print(line)
    line = f"{'all':22s}"
    for r in results:
        n = sum(x["n"] for x in r["scenes"])
        cer = sum(x["cer"] * x["n"] for x in r["scenes"]) / max(n, 1)
        miss = sum(x["missed"] for x in r["scenes"])
        tx = sum(x["txs"] for x in r["scenes"])
        c, co = sum(x["calls"] for x in r["scenes"]), sum(x["calls_ok"] for x in r["scenes"])
        ex = sum(x["extra"] for x in r["scenes"])
        line += f"{100 * cer:9.1f}{miss:3d}/{tx:<2d}{co:4d}/{c:<3d}{ex:5d}"
        r["all"] = dict(cer=cer, missed=miss, txs=tx, calls=c, calls_ok=co, extra=ex)
    print(line)
    for r in results:
        if r["behind_max"] is not None:
            print(f"{Path(r['log']).name}: behind at most {r['behind_max']:.1f} s, at the end {r['behind_last']:.1f} s"
                  + ("  (still behind: the last transmissions may be missing from this log)" if r["behind_last"] > 1 else ""))
        if r["starts"]:
            print(f"{Path(r['log']).name}, by where the decoder starts (CER %): "
                  + ", ".join(f"{k} {100 * v:.1f} ({n} chars)" for k, (v, n) in r["starts"].items()))
        if r["factors"]:
            print(f"{Path(r['log']).name}, random scenes by factor (CER %): "
                  + ", ".join(f"{k} {100 * v:.1f}" for k, v in r["factors"].items()))
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
