"""Build a low-rank student from the teacher by truncated SVD.

Every encoder projection W [out, in] (FFN, attention in/out, conv-module
pointwise) becomes B @ A with B = U_r sqrt(S_r), A = sqrt(S_r) V_r^T.
Everything else (frontend, norms, depthwise convs, classifier) is copied.
The frontend runs in float (no fake-quant) so gradients flow through it.
"""
from __future__ import annotations

import torch

from .model import ConformerCTC, LowRankLinear, ModelConfig


@torch.no_grad()
def svd_student(teacher: ConformerCTC, rank: int, dropout: float = 0.05) -> ConformerCTC:
    cfg = ModelConfig(**{**teacher.cfg.to_dict(), "rank": rank, "dropout": dropout, "frontend_act_scales": None})
    cfg.frontend_channels = tuple(cfg.frontend_channels)
    student = ConformerCTC(cfg)
    t_mods = dict(teacher.named_modules())
    t_params = dict(teacher.named_parameters())
    for name, mod in student.named_modules():
        if isinstance(mod, LowRankLinear):
            if name.endswith("self_attn.in_proj"):
                parent = name[: -len(".in_proj")]
                W = t_params[parent + ".in_proj_weight"]
                b = t_params[parent + ".in_proj_bias"]
            else:
                W, b = t_mods[name].weight, t_mods[name].bias
            U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
            r = rank
            sq = S[:r].sqrt()
            mod.B.weight.copy_(U[:, :r] * sq)
            mod.A.weight.copy_(sq[:, None] * Vh[:r])
            mod.B.bias.copy_(b)
    # copy the rest by name
    s_sd = student.state_dict()
    for k, v in teacher.state_dict().items():
        if k in s_sd and s_sd[k].shape == v.shape:
            s_sd[k].copy_(v)
    student.load_state_dict(s_sd)
    return student
