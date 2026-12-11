"""Export a trained student to ONNX in the same format as deepcw-engine.

    python -m deepcw_distill.export runs/s128x6/best.pt --out export/s128x6.onnx --int8

Writes <out>.onnx, <out>.onnx.json (metadata copied from the teacher) and,
with --int8, <out>_int8.onnx (+json) with MatMul weights quantised.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from .model import ConformerCTC, ModelConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher-meta", default="third_party/deepcw-engine/model.onnx.json")
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--int8", action="store_true")
    a = ap.parse_args()

    ck = torch.load(a.checkpoint, map_location="cpu")
    cfg_d = dict(ck["config"])
    cfg_d["frontend_channels"] = tuple(cfg_d["frontend_channels"])
    if cfg_d.get("frontend_act_scales") is not None:
        cfg_d["frontend_act_scales"] = tuple(cfg_d["frontend_act_scales"])
    cfg = ModelConfig(**cfg_d)
    model = ConformerCTC(cfg)
    model.load_state_dict(ck["ema"] if "ema" in ck else ck["model"])
    model.eval()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 1, 400, cfg.freq_bins)
    torch.onnx.export(
        model, (dummy,), str(out), input_names=["spectrogram"], output_names=["log_probs"],
        dynamic_axes={"spectrogram": {0: "batch", 2: "time"}, "log_probs": {0: "batch", 1: "frames"}},
        opset_version=a.opset, dynamo=False,
    )
    shutil.copy(a.teacher_meta, str(out) + ".json")
    print("wrote", out)

    if a.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        q = out.with_name(out.stem + "_int8.onnx")
        quantize_dynamic(str(out), str(q), op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)
        shutil.copy(a.teacher_meta, str(q) + ".json")
        print("wrote", q)


if __name__ == "__main__":
    main()
