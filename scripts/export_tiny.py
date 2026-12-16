"""Write a streaming student as a .dcwt blob for distillcw-tiny (embedded/tiny), the engine
of the ESP32 decoder (docs/en/esp32.md).

    python scripts/export_tiny.py runs/st120la/best.pt --out export/st120la.dcwt

Layout, all little-endian:
    b"DCWT", u32 version (2), u32 count of config words, the config words (CONFIG below),
    u32 tensor count, then per tensor:
        u16 name length, name (ASCII), u8 ndim, u32 dims[ndim],
        zero padding to a 16-byte offset, float32 data (row-major).
The 16-byte alignment lets SIMD dot products (esp-dsp on the ESP32-S3) read rows in place.
Batch norms are folded into the convolution before them; LayerNorm eps is 1e-5. The
prosign fold (Fold42) is stored as two small tensors of class indices. The last config word,
mixer_kernel, is 0 for self-attention; blobs without it (13 words) are attention models.
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepcw_distill.export import load_checkpoint  # noqa: E402

CONFIG = ["freq_bins", "num_classes", "d_model", "num_layers", "num_heads", "ffn_mult", "conv_kernel",
          "chunk", "left_chunks", "lookahead_chunks", "fe0", "fe1", "fe2", "mixer_kernel"]


def fold_bn(w: torch.Tensor, b: torch.Tensor | None, bn) -> tuple[torch.Tensor, torch.Tensor]:
    """Conv weight [out, ...] and bias, followed by eval-mode BatchNorm -> one conv."""
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w2 = w * s.reshape(-1, *([1] * (w.dim() - 1)))
    b0 = b if b is not None else torch.zeros_like(bn.running_mean)
    return w2, (b0 - bn.running_mean) * s + bn.bias


def tensors(model) -> list[tuple[str, np.ndarray]]:
    m, cfg = model, model.cfg
    out: list[tuple[str, torch.Tensor]] = []

    def ln(name, mod):
        assert abs(mod.eps - 1e-5) < 1e-12
        out.append((f"{name}.g", mod.weight)); out.append((f"{name}.b", mod.bias))

    def lin(name, mod):
        out.append((f"{name}.w", mod.weight)); out.append((f"{name}.b", mod.bias))

    for i, (conv, bn) in enumerate(zip(m.frontend.convs, m.frontend.norms)):
        w, b = fold_bn(conv.weight, conv.bias, bn)
        out += [(f"fe{i}.w", w), (f"fe{i}.b", b)]
    lin("in_proj", m.input_projection)
    ln("in_norm", m.input_norm)
    for j, blk in enumerate(m.encoder):
        p = f"L{j}"
        for f in ("ffn1", "ffn2"):
            ff = getattr(blk, f)
            ln(f"{p}.{f}.norm", ff.norm); lin(f"{p}.{f}.l1", ff.linear1); lin(f"{p}.{f}.l2", ff.linear2)
        if cfg.mixer == "conv":           # the conv mixer: L{j}.mix.norm, .mix.pw_in, .mix.dw.*, .mix.pw_out
            mm = blk.mix
            ln(f"{p}.mix.norm", mm.norm)
            lin(f"{p}.mix.pw_in", mm.pointwise_in)
            w, b = fold_bn(mm.depthwise.weight[:, 0, :], mm.depthwise.bias, mm.dw_norm)
            out += [(f"{p}.mix.dw.w", w), (f"{p}.mix.dw.b", b)]
            lin(f"{p}.mix.pw_out", mm.pointwise_out)
        else:
            ln(f"{p}.attn_norm", blk.attn_norm)
            out += [(f"{p}.qkv.w", blk.self_attn.in_proj_weight), (f"{p}.qkv.b", blk.self_attn.in_proj_bias)]
            lin(f"{p}.attn_out", blk.self_attn.out_proj)
        cm = blk.conv_module
        ln(f"{p}.conv_norm", cm.norm)
        lin(f"{p}.pw_in", cm.pointwise_in)
        w, b = fold_bn(cm.depthwise.weight[:, 0, :], cm.depthwise.bias, cm.dw_norm)
        out += [(f"{p}.dw.w", w), (f"{p}.dw.b", b)]
        lin(f"{p}.pw_out", cm.pointwise_out)
        ln(f"{p}.final_norm", blk.final_norm)
    ln("out_norm", m.output_norm)
    lin("cls", m.classifier)
    if cfg.num_classes > 42:
        from deepcw_distill.prosign import _letters
        out += [("fold.first", torch.tensor(_letters(0), dtype=torch.float32)),
                ("fold.second", torch.tensor(_letters(1), dtype=torch.float32))]
    return [(n, t.detach().float().contiguous().numpy()) for n, t in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model = load_checkpoint(a.checkpoint)
    cfg = model.cfg
    if not (cfg.causal and cfg.pos == "rope" and cfg.chunk and cfg.frontend_norm == "batch"
            and cfg.rank is None and cfg.conv_norm == "batch" and len(cfg.frontend_channels) == 3):
        raise SystemExit("not a streaming student distillcw-tiny can run")
    vals = {k: getattr(cfg, k) for k in CONFIG[:10]}
    vals.update(fe0=cfg.frontend_channels[0], fe1=cfg.frontend_channels[1], fe2=cfg.frontend_channels[2],
                mixer_kernel=cfg.mixer_kernel if cfg.mixer == "conv" else 0)
    buf = bytearray(b"DCWT") + struct.pack("<II", 2, len(CONFIG))
    buf += struct.pack(f"<{len(CONFIG)}I", *[int(vals[k]) for k in CONFIG])
    ts = tensors(model)
    buf += struct.pack("<I", len(ts))
    for name, arr in ts:
        nb = name.encode()
        buf += struct.pack("<H", len(nb)) + nb + struct.pack("<B", arr.ndim)
        buf += struct.pack(f"<{arr.ndim}I", *arr.shape)
        buf += b"\0" * (-len(buf) % 16)
        buf += arr.astype("<f4").tobytes()
    Path(a.out).write_bytes(bytes(buf))
    n = sum(arr.size for _, arr in ts)
    print(f"wrote {a.out}: {len(ts)} tensors, {n} floats, {len(buf) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
