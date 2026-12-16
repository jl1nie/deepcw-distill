"""Check the ROCm fast-conv paths (docs/en/rocm_speed_plan.md, check 1) against the plain convs.

Each path runs in its own process, since DEEPCW_FAST_CONV is read at import:

    DEEPCW_FAST_CONV=0 python scripts/check_fast_conv.py run  --out /tmp/fc0.pt
    DEEPCW_FAST_CONV=1 python scripts/check_fast_conv.py run  --out /tmp/fc1.pt
    python scripts/check_fast_conv.py compare /tmp/fc0.pt /tmp/fc1.pt

`run` builds each model (fixed seeds; the teacher from its ONNX), compiles it, and on the GPU
under bf16 autocast records the output, its dtype and (students) every parameter's gradient
for clips of 4 and 12 s (the shortest and longest training lengths). Dropout is off; BatchNorm uses batch statistics in both paths
(the buffers are restored after each case). `compare` adds an fp32 eager reference on the
same inputs and prints, per model and length: output dtypes, the largest output difference
between the paths, and each path's worst relative gradient error against fp32. The bar: the
new path's error at most 1.2x the old path's, and the same output dtype.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepcw_distill import model as M  # noqa: E402

# Only what exercises a different path: the teacher (non-causal padding, kernel 17, folded
# bias, fake-quant input, forward only), a causal student (kernel 15, the weight gradient) and
# st120c (its 48-64 tap conv mixer must keep the Conv1d). Other students run the same code.
MODELS = ["teacher", "st96x4", "st120c"]
SECONDS = [4, 12]
BATCH = 8


def build(name: str) -> torch.nn.Module:
    if name == "teacher":
        from deepcw_distill.teacher import load_teacher
        return load_teacher("third_party/deepcw-engine/model.onnx")
    torch.manual_seed(1234)
    m = M.ConformerCTC(M.make_config(name))
    for mod in m.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    return m


def frames(sec: int) -> int:
    return 1 + (sec * 3200 - 256) // 48 + 4      # about what features() gives for sec seconds


def inputs(sec: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(sec)
    return torch.rand(BATCH, 1, frames(sec), 65, generator=g) * 3.0


def case(m: torch.nn.Module, x: torch.Tensor, train: bool, compiled: bool, amp: bool):
    dev = next(m.parameters()).device
    bufs = {k: v.clone() for k, v in m.state_dict().items() if "running" in k or "num_batches" in k}
    m.train(train)
    fwd = torch.compile(m, dynamic=False) if compiled else m
    m.zero_grad(set_to_none=True)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp), torch.set_grad_enabled(train):
        y = fwd(x.to(dev))
    rec = {"dtype": str(y.dtype), "out": y.detach().float().cpu()}
    if train:
        y.float().square().mean().backward()
        rec["grads"] = {n: p.grad.detach().float().cpu() for n, p in m.named_parameters() if p.grad is not None}
    m.load_state_dict({**m.state_dict(), **bufs})
    return rec


def run(a):
    torch.backends.cudnn.benchmark = False
    res = {"fast_conv": M._FAST_CONV}
    for name in a.models:
        m = build(name).cuda()
        train = name != "teacher"
        for sec in a.seconds:
            torch._dynamo.reset()
            res[(name, sec)] = case(m, inputs(sec), train, compiled=True, amp=True)
            print(name, sec, res[(name, sec)]["dtype"], flush=True)
    torch.save(res, a.out)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def compare(a):
    old, new = torch.load(a.old, weights_only=False), torch.load(a.new, weights_only=False)
    assert not old["fast_conv"] and new["fast_conv"], "run the old path with DEEPCW_FAST_CONV=0, the new with =1"
    ok = True
    for name in a.models:
        m = build(name).cuda()
        train = name != "teacher"
        for sec in a.seconds:
            if (name, sec) not in old:
                continue
            ref = case(m, inputs(sec), train, compiled=False, amp=False)      # fp32 eager
            o, n = old[(name, sec)], new[(name, sec)]
            line = (f"{name:8s} {sec:2d}s  dtype {o['dtype']}/{n['dtype']}  out: old-new {(o['out'] - n['out']).abs().max():.2e}"
                    f"  vs fp32 old {rel(o['out'], ref['out']):.2e} new {rel(n['out'], ref['out']):.2e}")
            bad = o["dtype"] != n["dtype"] or rel(n["out"], ref["out"]) > 1.2 * rel(o["out"], ref["out"]) + 1e-6
            if train:
                eo = max(rel(o["grads"][k], ref["grads"][k]) for k in ref["grads"])
                en = max(rel(n["grads"][k], ref["grads"][k]) for k in ref["grads"])
                worst = max(ref["grads"], key=lambda k: rel(n["grads"][k], ref["grads"][k]) / max(rel(o["grads"][k], ref["grads"][k]), 1e-6))
                ratio = rel(n["grads"][worst], ref["grads"][worst]) / max(rel(o["grads"][worst], ref["grads"][worst]), 1e-6)
                line += f"  grad err old {eo:.2e} new {en:.2e}  worst ratio {ratio:.2f} ({worst})"
                bad |= en > 1.2 * eo + 1e-6 or ratio > 1.2 and rel(n["grads"][worst], ref["grads"][worst]) > 1e-3
            print(("FAIL " if bad else "ok   ") + line, flush=True)
            ok &= not bad
    print("all ok" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("old")
    c.add_argument("new")
    for p in (r, c):
        p.add_argument("--models", nargs="+", default=MODELS)
        p.add_argument("--seconds", nargs="+", type=int, default=SECONDS)
    a = ap.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    run(a) if a.cmd == "run" else compare(a)


if __name__ == "__main__":
    main()
