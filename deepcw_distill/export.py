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


def load_checkpoint(path: str) -> ConformerCTC:
    ck = torch.load(path, map_location="cpu")
    cfg_d = dict(ck["config"])
    cfg_d["frontend_channels"] = tuple(cfg_d["frontend_channels"])
    if cfg_d.get("frontend_act_scales") is not None:
        cfg_d["frontend_act_scales"] = tuple(cfg_d["frontend_act_scales"])
    model = ConformerCTC(ModelConfig(**cfg_d))
    model.load_state_dict(ck["ema"] if "ema" in ck else ck["model"])
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher-meta", default="third_party/deepcw-engine/model.onnx.json")
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--int8", action="store_true")
    a = ap.parse_args()

    model = load_checkpoint(a.checkpoint)
    cfg = model.cfg
    full = model
    if cfg.num_classes > 42:
        # prosign tokens: fold back to the teacher's 42 classes so the file stays drop-in
        from .prosign import Fold42

        class _Full42(torch.nn.Module):
            def __init__(self, m):
                super().__init__(); self.m = m; self.f = Fold42()

            def forward(self, x):
                return self.f(self.m(x))[0]
        full = _Full42(model).eval()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 1, 400, cfg.freq_bins)
    torch.onnx.export(
        full, (dummy,), str(out), input_names=["spectrogram"], output_names=["log_probs"],
        dynamic_axes={"spectrogram": {0: "batch", 2: "time"}, "log_probs": {0: "batch", 1: "frames"}},
        opset_version=a.opset, dynamo=False,
    )
    shutil.copy(a.teacher_meta, str(out) + ".json")
    print("wrote", out)

    targets = [out]
    if cfg.chunk is not None and cfg.causal and cfg.pos == "rope":
        from .streaming import StreamingStep, export_streaming_onnx
        sp = out.with_name(out.stem + "_stream.onnx")
        names = export_streaming_onnx(model, str(sp), a.opset)
        meta = json.load(open(a.teacher_meta))
        step = StreamingStep(model)
        meta.update({
            "streaming": True, "chunk_encoder_frames": cfg.chunk, "chunk_input_frames": 2 * cfg.chunk,
            "left_context_frames": cfg.chunk * cfg.left_chunks,
            # >0: each step returns the log_probs of the chunk *before* the one fed; drop the
            # first lookahead_chunks steps' outputs
            "lookahead_chunks": cfg.lookahead_chunks,
            "state_names": names,
            "state_shapes": {n: list(v) for n, v in step.state_shapes(1).items()},
            "onnx_input_layout": ["batch", "channel", "time(2*chunk)", "frequency"],
        })
        json.dump(meta, open(str(sp) + ".json", "w"), indent=2)
        print("wrote", sp, f"(chunk {cfg.chunk} frames = {cfg.chunk * 0.03:.2f} s)")
        targets.append(sp)

    if a.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        for t in targets:
            q = t.with_name(t.stem + "_int8.onnx")
            quantize_dynamic(str(t), str(q), op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)
            shutil.copy(str(t) + ".json", str(q) + ".json")
            print("wrote", q)


if __name__ == "__main__":
    main()
