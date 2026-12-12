from __future__ import annotations

import numpy as np

from .synth import BLANK, CHARS, PROSIGN_TOKENS


def greedy(log_probs: np.ndarray) -> str:
    """Plain CTC greedy decode of [T, C] -> text (collapsed spaces)."""
    ids = log_probs.argmax(-1)
    out, prev = [], -1
    for i in ids:
        i = int(i)
        if i != prev and i != BLANK:
            out.append(CHARS[i] if i < len(CHARS) else PROSIGN_TOKENS[i - BLANK - 1])
        prev = i
    return " ".join("".join(out).split())


def edit_distance(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]


def cer(hyps: list[str], refs: list[str]) -> float:
    e = sum(edit_distance(h, r) for h, r in zip(hyps, refs))
    n = sum(max(len(r), 1) for r in refs)
    return 100.0 * e / n
