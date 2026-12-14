"""Write a .dcwt blob for distillcw-tiny from a streaming ONNX (plus its .json sidecar), with
no torch and no checkpoint. This gives the same layout as scripts/export_tiny.py:

    python scripts/onnx_to_tiny.py apps/distillcw/models/model_stream.onnx --out export/st120la.dcwt

Needs only onnx and numpy. The exporter's constant folding has already merged batch norms into
the convolutions. Linear weights are anonymous MatMul initializers stored as [in, out]. Each
one is named after the bias initializer that the Add right after it uses, then transposed
back to torch's [out, in]. Check the result with
`DISTILLCW_TINY_PAIR=<onnx>,<dcwt> cargo test --release --test vs_onnx` in embedded/.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

CONFIG = ["freq_bins", "num_classes", "d_model", "num_layers", "num_heads", "ffn_mult", "conv_kernel",
          "chunk", "left_chunks", "lookahead_chunks", "fe0", "fe1", "fe2"]


def load(path: Path):
    g = onnx.load(str(path)).graph
    inits = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    consumers: dict[str, list] = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    named: dict[str, np.ndarray] = dict(inits)
    convs = []
    for n in g.node:
        if n.op_type == "Conv":
            convs.append((inits[n.input[1]], inits[n.input[2]]))
        elif n.op_type == "MatMul" and n.input[1] in inits and n.input[1].startswith("onnx::"):
            biases = [i for c in consumers.get(n.output[0], []) if c.op_type == "Add"
                      for i in c.input if i in inits and i.endswith("bias")]
            if len(biases) != 1:
                raise SystemExit(f"cannot name {n.input[1]}: biases {biases}")
            wname = biases[0][: -len("bias")] + "weight"
            w = inits[n.input[1]].T
            if wname in named and not np.array_equal(named[wname], w):
                raise SystemExit(f"two different weights for {wname}")
            named[wname] = w
    return named, convs


def tensors(named, convs, cfg) -> list[tuple[str, np.ndarray]]:
    out: list[tuple[str, np.ndarray]] = []

    def ln(name, mod):
        out.append((f"{name}.g", named[f"m.{mod}.weight"])); out.append((f"{name}.b", named[f"m.{mod}.bias"]))

    def lin(name, mod):
        out.append((f"{name}.w", named[f"m.{mod}.weight"])); out.append((f"{name}.b", named[f"m.{mod}.bias"]))

    if len(convs) != 3 + cfg["num_layers"]:
        raise SystemExit(f"expected {3 + cfg['num_layers']} convolutions, found {len(convs)}")
    for i in range(3):
        out += [(f"fe{i}.w", convs[i][0]), (f"fe{i}.b", convs[i][1])]
    lin("in_proj", "input_projection")
    ln("in_norm", "input_norm")
    for j in range(cfg["num_layers"]):
        p, e = f"L{j}", f"encoder.{j}"
        for f in ("ffn1", "ffn2"):
            ln(f"{p}.{f}.norm", f"{e}.{f}.norm"); lin(f"{p}.{f}.l1", f"{e}.{f}.linear1")
            lin(f"{p}.{f}.l2", f"{e}.{f}.linear2")
        ln(f"{p}.attn_norm", f"{e}.attn_norm")
        out += [(f"{p}.qkv.w", named[f"m.{e}.self_attn.in_proj_weight"]),
                (f"{p}.qkv.b", named[f"m.{e}.self_attn.in_proj_bias"])]
        lin(f"{p}.attn_out", f"{e}.self_attn.out_proj")
        ln(f"{p}.conv_norm", f"{e}.conv_module.norm")
        lin(f"{p}.pw_in", f"{e}.conv_module.pointwise_in")
        w, b = convs[3 + j]
        out += [(f"{p}.dw.w", w[:, 0, :]), (f"{p}.dw.b", b)]
        lin(f"{p}.pw_out", f"{e}.conv_module.pointwise_out")
        ln(f"{p}.final_norm", f"{e}.final_norm")
    ln("out_norm", "output_norm")
    lin("cls", "classifier")
    if cfg["num_classes"] > 42:
        # Fold42's one-hot rows -> the class index of each prosign's first / second letter
        out += [("fold.first", named["fold.a1"].argmax(1).astype(np.float32)),
                ("fold.second", named["fold.a2"].argmax(1).astype(np.float32))]
    return [(n, np.ascontiguousarray(t, dtype=np.float32)) for n, t in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = json.loads(Path(a.onnx + ".json").read_text())
    named, convs = load(Path(a.onnx))
    d_model = named["m.input_norm.weight"].shape[0]
    k = meta["state_shapes"]["k0"]
    cfg = dict(
        freq_bins=meta["spectrogram_frequency_bins"],
        num_classes=named["m.classifier.bias"].shape[0],
        d_model=d_model,
        num_layers=sum(1 for n in named if n.endswith(".final_norm.weight")),
        num_heads=k[1],
        ffn_mult=named["m.encoder.0.ffn1.linear1.bias"].shape[0] // d_model,
        conv_kernel=convs[3][0].shape[-1],
        chunk=meta["chunk_encoder_frames"],
        left_chunks=meta["left_context_frames"] // meta["chunk_encoder_frames"],
        lookahead_chunks=meta.get("lookahead_chunks", 0),
        fe0=convs[0][0].shape[0], fe1=convs[1][0].shape[0], fe2=convs[2][0].shape[0],
    )
    assert k[1] * k[3] == d_model
    buf = bytearray(b"DCWT") + struct.pack("<II", 2, len(CONFIG))
    buf += struct.pack(f"<{len(CONFIG)}I", *[int(cfg[k]) for k in CONFIG])
    ts = tensors(named, convs, cfg)
    buf += struct.pack("<I", len(ts))
    for name, arr in ts:
        nb = name.encode()
        buf += struct.pack("<H", len(nb)) + nb + struct.pack("<B", arr.ndim)
        buf += struct.pack(f"<{arr.ndim}I", *arr.shape)
        buf += b"\0" * (-len(buf) % 16)
        buf += arr.astype("<f4").tobytes()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_bytes(bytes(buf))
    n = sum(arr.size for _, arr in ts)
    print(cfg)
    print(f"wrote {a.out}: {len(ts)} tensors, {n} floats, {len(buf) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
