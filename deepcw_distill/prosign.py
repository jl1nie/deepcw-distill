"""Prosign tokens <-> the teacher's 42-class contract.

A student with num_classes 46 has one class per run-together prosign (BK, KN, AR, SK; ids
42..45, after BLANK). Two helpers map its output back to the 42 classes:

* ``fold_kd``: for the KL term against the teacher, which has no prosign classes. The
  prosign's probability is added to its first letter (prosign spans are KL-masked anyway).
* ``Fold42``: for the drop-in ONNX. A prosign emitted at frame t becomes its first letter
  at t and its second letter at t+1: frame t keeps the 42-class distribution with the
  prosign mass on letter 1, and a share q = P(prosign at t) of frame t+1's blank mass moves
  to letter 2. Greedy decoding of the result reads "B K" -> "BK" (no space), as the
  42-class teacher would. Streaming needs the last frame's q, carried as state.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .synth import BLANK, CHAR_TO_ID, PROSIGN_TOKENS

N42 = 42


def _letters(i: int) -> list[int]:
    return [CHAR_TO_ID[PROSIGN_TOKENS[j][i]] for j in range(len(PROSIGN_TOKENS))]


def fold_kd(lp: torch.Tensor) -> torch.Tensor:
    """[..., 46] log-probs -> [..., 42] log-probs, prosign mass on its first letter."""
    if lp.shape[-1] == N42:
        return lp
    base = lp[..., :N42]
    first = torch.tensor(_letters(0), device=lp.device)
    p = torch.zeros_like(base)
    p = p.index_add(-1, first, lp[..., N42:].exp())
    return torch.logaddexp(base, torch.log(p.clamp_min(1e-30)))


class Fold42(nn.Module):
    def __init__(self):
        super().__init__()
        a1 = torch.zeros(len(PROSIGN_TOKENS), N42); a2 = torch.zeros(len(PROSIGN_TOKENS), N42)
        for j, (c1, c2) in enumerate(zip(_letters(0), _letters(1))):
            a1[j, c1] = 1.0; a2[j, c2] = 1.0
        self.register_buffer("a1", a1)
        self.register_buffer("a2", a2)

    def forward(self, lp: torch.Tensor, prev: torch.Tensor | None = None):
        """lp [B,T,46] log-probs; prev [B,4] prosign probs of the frame before (streaming).
        Returns ([B,T,42] log-probs, [B,4] prosign probs of the last frame)."""
        p = lp.exp()
        pb, pp = p[..., :N42], p[..., N42:]                          # [B,T,42], [B,T,4]
        cur = pb + pp @ self.a1                                        # letter 1 at t
        if prev is None:
            prev = torch.zeros_like(pp[:, 0])
        pp_prev = torch.cat([prev[:, None], pp[:, :-1]], dim=1)        # prosign probs at t-1
        q = pp_prev.sum(-1, keepdim=True)                              # [B,T,1]
        two = pp_prev @ self.a2 / q.clamp_min(1e-12)                   # letter-2 distribution
        # only the frame's *blank* mass turns into letter 2, so a space or letter that CTC put
        # on the very next frame is kept (and a repeated prosign frame just delays letter 2)
        moved = q * cur[..., BLANK:BLANK + 1]
        out = cur + moved * two
        out = torch.cat([out[..., :BLANK], out[..., BLANK:BLANK + 1] - moved, out[..., BLANK + 1:]], dim=-1)
        return torch.log(out.clamp_min(1e-30)), pp[:, -1]
