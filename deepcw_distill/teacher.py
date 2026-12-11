"""Rebuild DeepCW's model.onnx as a PyTorch module so it can run on the GPU.

The ONNX graph is walked to find which anonymous MatMul weight belongs to which
layer (each MatMul is followed by an Add whose bias has a readable name).
Use scripts/verify_teacher.py to check it matches ONNX Runtime.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .model import ConformerCTC, ModelConfig


def _load_onnx(path: str | Path):
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path))
    graph = model.graph
    init = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    return graph, init


def onnx_to_state_dict(path: str | Path) -> tuple[dict[str, torch.Tensor], list[float]]:
    graph, init = _load_onnx(path)
    nodes = list(graph.node)
    sd: dict[str, np.ndarray] = {}
    consumers: dict[str, list] = {}
    for n in nodes:
        for x in n.input:
            consumers.setdefault(x, []).append(n)

    # Plain named tensors (biases, norms, pointwise/depthwise convs, out_proj).
    for name, arr in init.items():
        if name.startswith(("encoder.", "input_", "output_norm", "classifier")):
            sd[name] = arr

    # MatMul weights are stored as [in, out] under anonymous names.
    for n in nodes:
        if n.op_type != "MatMul" or n.input[1] not in init:
            continue
        nxt = [c for c in consumers.get(n.output[0], []) if c.op_type == "Add"]
        bias = next((x for c in nxt for x in c.input if x in init and x.endswith("bias")), None)
        if bias is None:
            raise RuntimeError(f"cannot map MatMul {n.name}")
        w = init[n.input[1]].T
        if bias.endswith("in_proj_bias"):
            sd[bias.replace("in_proj_bias", "in_proj_weight")] = w
        else:
            sd[bias[: -len("bias")] + "weight"] = w

    # Frontend: int8 weights + per-channel scale, GroupNorm affine via Mul/Add.
    act_scales = []
    gn_layers = [n for n in nodes if n.op_type == "Add" and n.output[0].startswith("group_norm")]
    for i in range(3):
        q = init[f"frontend_qdq_{i}_weight_int8"].astype(np.float32)
        s = init[f"frontend_qdq_{i}_weight_scale"].astype(np.float32)
        z = init[f"frontend_qdq_{i}_weight_zero_point"].astype(np.float32)
        sd[f"frontend.convs.{i}.weight"] = (q - z[:, None, None, None]) * s[:, None, None, None]
        zp = init[f"frontend_qdq_{i}_input_zero_point"]
        if zp.dtype != np.uint8 or int(zp) != 0:
            raise RuntimeError(f"unexpected activation zero point {zp!r} ({zp.dtype})")
        act_scales.append(float(init[f"frontend_qdq_{i}_input_scale"]))
        add = gn_layers[i]
        mul = next(n for n in nodes if n.output[0] == add.input[0])
        sd[f"frontend.norms.{i}.weight"] = init[mul.input[1]].reshape(-1)
        sd[f"frontend.norms.{i}.bias"] = init[add.input[1]].reshape(-1)

    # 1x1 Conv1d weights [out, in, 1] -> Linear weights [out, in]
    for k in list(sd):
        if ".pointwise_" in k and k.endswith(".weight") and sd[k].ndim == 3:
            sd[k] = sd[k][:, :, 0]
    return {k: torch.from_numpy(np.array(v, dtype=np.float32)) for k, v in sd.items()}, act_scales


def load_teacher(path: str | Path, fake_quant: bool = True) -> ConformerCTC:
    sd, scales = onnx_to_state_dict(path)
    cfg = ModelConfig.teacher()
    if fake_quant:
        cfg.frontend_act_scales = tuple(scales)
    model = ConformerCTC(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Identity dw_norm has no params; nothing else should be missing.
    if missing or unexpected:
        raise RuntimeError(f"teacher load mismatch: missing={missing} unexpected={unexpected}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
