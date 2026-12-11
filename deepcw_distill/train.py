"""Distil DeepCW into a smaller Conformer-CTC student.

    python -m deepcw_distill.train --preset s128x6 --out runs/s128x6

Loss = alpha * CTC(student, synthetic labels)
     + (1 - alpha) * tau^2 * KL(teacher_tau || student_tau)   (per frame)
Unlabeled real audio (--real-dir) contributes only the KL term.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import CWBatches, fixed_eval_set
from .decode import cer, greedy
from .features import spectrogram
from .model import ConformerCTC, count_params, make_config
from .synth import BLANK
from .svd_init import svd_student
from .teacher import load_teacher


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="third_party/deepcw-engine/model.onnx")
    ap.add_argument("--preset", default="s128x6",
                    help="s128x6 / s128x4 / s96x6 / s64x6 (from scratch), svdR e.g. svd48 (teacher factorised "
                         "to rank R), st96 / st128 (streaming)")
    ap.add_argument("--chunk", type=int, help="streaming: chunk length in encoder frames (30 ms)")
    ap.add_argument("--left-chunks", type=int, help="streaming: number of past chunks attended")
    ap.add_argument("--d-model", type=int)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--heads", type=int)
    ap.add_argument("--attn-left", type=int, help="local attention: past frames (30 ms each)")
    ap.add_argument("--attn-right", type=int, help="local attention: future frames (lookahead)")
    ap.add_argument("--out", default="runs/student")
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--durations", default="4,8,12", help="clip lengths in seconds, one per batch")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--warmup", type=int, default=3000)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--alpha", type=float, default=0.3, help="weight of the CTC term")
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--kd-delay", type=int, default=0,
                    help="compare student frame t with teacher frame t-D (streaming students emit later)")
    ap.add_argument("--blank-weight", type=float, default=1.0,
                    help="KL weight for frames where the teacher is >99%% blank")
    ap.add_argument("--peak-floor", type=float, default=1e-3,
                    help="noise-floor clamp relative to the clip peak (same as the reference preprocessing)")
    ap.add_argument("--kd-max-snr", type=float, default=None,
                    help="optionally skip the KL term for synthetic clips above this SNR")
    ap.add_argument("--real-dir", help="folder of unlabeled .wav recordings")
    ap.add_argument("--real-frac", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    ap.add_argument("--teacher-amp", action="store_true", help="run the teacher under autocast too (default fp32)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-clips", type=int, default=64)
    ap.add_argument("--eval-snrs", default="99,30,10,-10,-12,-14,-15,-16")
    ap.add_argument("--eval-w1aw", help="W1AW eval set (.npz from `deepcw_distill.w1aw build`); logged as w1aw_cer")
    ap.add_argument("--eval-w1aw-snrs", default="99,-10,-13", help="99 = clean recording")
    ap.add_argument("--eval-w1aw-clips", type=int, default=256)
    ap.add_argument("--resume")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def kd_loss(s_logp: torch.Tensor, t_logp: torch.Tensor, tau: float, blank_weight: float, mask: torch.Tensor | None = None):
    s = F.log_softmax(s_logp / tau, dim=-1)
    t = F.log_softmax(t_logp / tau, dim=-1)
    kl = (t.exp() * (t - s)).sum(-1)  # [B, T]
    w = torch.ones_like(kl)
    if blank_weight != 1.0:
        w = torch.where(t_logp[..., BLANK].exp() > 0.99, torch.full_like(kl, blank_weight), w)
    if mask is not None:
        w = w * mask
    return (kl * w).sum() / w.sum().clamp_min(1.0) * tau * tau


@torch.no_grad()
def evaluate(model, eval_set, device, amp_dtype, teacher_cache=None, teacher=None, peak_floor=1e-3):
    model.eval()
    res = {}
    for snr, (audio, refs) in eval_set.items():
        hyps = []
        for i in range(0, len(audio), 16):
            x = spectrogram(torch.from_numpy(audio[i:i + 16]).to(device), peak_floor)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                lp = model(x)
            hyps += [greedy(o) for o in lp.float().cpu().numpy()]
        res[snr] = cer(hyps, refs)
        if teacher is not None and teacher_cache is not None and snr not in teacher_cache:
            th = []
            for i in range(0, len(audio), 16):
                x = spectrogram(torch.from_numpy(audio[i:i + 16]).to(device), peak_floor)
                th += [greedy(o) for o in teacher(x).float().cpu().numpy()]
            teacher_cache[snr] = cer(th, refs)
    model.train()
    return res


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[a.amp]
    if device.type == "cpu":
        amp_dtype = None

    cfg = make_config(a.preset, d_model=a.d_model, num_layers=a.layers, num_heads=a.heads,
                      attn_left=a.attn_left, attn_right=a.attn_right, chunk=a.chunk, left_chunks=a.left_chunks)
    teacher = load_teacher(a.teacher).to(device)
    if cfg.rank is not None and a.preset.startswith("svd"):
        student = svd_student(teacher.cpu(), cfg.rank, cfg.dropout).to(device)
        teacher.to(device)
        cfg = student.cfg
    else:
        student = ConformerCTC(cfg).to(device)
    ema = copy.deepcopy(student).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    print(f"student {a.preset}: {count_params(student):,} params | teacher {count_params(teacher):,}")
    json.dump({"preset": a.preset, "config": cfg.to_dict(), "args": vars(a)}, open(out / "config.json", "w"), indent=2)

    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * (0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)) * 0.95 + 0.05))
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)
    step = 0
    best = math.inf
    if a.resume:
        # Load to CPU: with map_location=device AdamW's "step" counters land on the GPU, and
        # the non-capturable optimizer then syncs on every param each step (~40% slower).
        ck = torch.load(a.resume, map_location="cpu")
        student.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck.get("best", math.inf)

    fwd = torch.compile(student) if a.compile else student
    durations = [float(x) for x in a.durations.split(",")]
    loader = DataLoader(CWBatches(a.batch, durations, seed=a.seed + step, real_dir=a.real_dir, real_frac=a.real_frac),
                        batch_size=None, num_workers=a.workers, pin_memory=device.type == "cuda",
                        persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers > 0 else None)
    eval_set = fixed_eval_set(a.eval_clips, [float(s) for s in a.eval_snrs.split(",")])
    teacher_cer: dict = {}
    w1aw_set, teacher_w1aw = None, {}
    if a.eval_w1aw:
        from .w1aw import load_eval
        w1aw_set = load_eval(a.eval_w1aw, [float(s) for s in a.eval_w1aw_snrs.split(",")],
                             max_clips=a.eval_w1aw_clips)
    log = open(out / "log.jsonl", "a")

    t0 = time.time()
    student.train()
    for batch in loader:
        if step >= a.steps:
            break
        audio = batch["audio"].to(device, non_blocking=True)
        labeled = batch["labeled"].to(device)
        x = spectrogram(audio, a.peak_floor)
        with torch.no_grad(), torch.autocast(device.type, dtype=amp_dtype,
                                             enabled=a.teacher_amp and amp_dtype is not None):
            t_lp = teacher(x).float()
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            s_lp = fwd(x).float()
        snr = batch["snr"].to(device)
        # NaN SNR (real audio) compares False, so real clips always keep the KL term.
        kd_mask = torch.ones_like(snr) if a.kd_max_snr is None else (~(snr > a.kd_max_snr)).float()
        kd_mask = kd_mask[:, None].expand(-1, s_lp.shape[1])
        if a.kd_delay > 0:
            D = a.kd_delay
            kd = kd_loss(s_lp[:, D:], t_lp[:, :-D], a.tau, a.blank_weight, kd_mask[:, D:])
        else:
            kd = kd_loss(s_lp, t_lp, a.tau, a.blank_weight, kd_mask)
        ctc = torch.zeros((), device=device)
        if a.alpha > 0 and labeled.any():
            idx = labeled.nonzero().squeeze(1)
            tl = batch["target_lengths"]
            # targets are concatenated only for labeled clips, in order
            ctc = F.ctc_loss(s_lp[idx].transpose(0, 1),
                             batch["targets"].to(device),
                             torch.full((len(idx),), s_lp.shape[1], dtype=torch.long, device=device),
                             tl[batch["labeled"]].to(device), blank=BLANK, zero_infinity=True)
        loss = a.alpha * ctc + (1 - a.alpha) * kd

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
        scaler.step(opt); scaler.update(); sched.step()
        with torch.no_grad():
            for pe, ps in zip(ema.parameters(), student.parameters()):
                pe.lerp_(ps, 1 - a.ema)
            for be, bs in zip(ema.buffers(), student.buffers()):
                be.copy_(bs)
        step += 1

        if step % 100 == 0:
            el = time.time() - t0
            print(f"step {step} loss {loss.item():.4f} kd {kd.item():.4f} ctc {ctc.item():.4f} "
                  f"gn {gn.item():.2f} lr {sched.get_last_lr()[0]:.2e} {100 / el:.2f} it/s", flush=True)
            t0 = time.time()
        if step % a.eval_every == 0 or step == a.steps:
            res = evaluate(ema, eval_set, device, amp_dtype, teacher_cer, teacher, a.peak_floor)
            mean = float(np.mean(list(res.values())))
            row = {"step": step, "student_cer": res, "teacher_cer": teacher_cer, "mean": mean}
            if w1aw_set is not None:
                row["w1aw_cer"] = evaluate(ema, w1aw_set, device, amp_dtype, teacher_w1aw, teacher, a.peak_floor)
                row["w1aw_teacher_cer"] = teacher_w1aw
            print("eval", json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n"); log.flush()
            ck = {"model": student.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                  "sched": sched.state_dict(), "step": step, "best": min(best, mean),
                  "config": cfg.to_dict(), "preset": a.preset}
            torch.save(ck, out / "last.pt")
            if mean < best:
                best = mean
                torch.save({"ema": ema.state_dict(), "config": cfg.to_dict(), "step": step, "cer": res}, out / "best.pt")
                print(f"  new best mean CER {best:.2f}%", flush=True)


if __name__ == "__main__":
    main()
