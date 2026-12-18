"""Distil DeepCW into a smaller Conformer-CTC student.

    python -m deepcw_distill.train --preset s128x6 --out runs/s128x6

Loss = alpha * CTC(student, synthetic labels)
     + (1 - alpha) * tau^2 * KL(teacher_tau || student_tau)   (per frame)
Unlabeled real audio (--real-dir) contributes only the KL term.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import itertools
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
from .features import spectrogram, spectrogram_train
from .model import ConformerCTC, count_params, make_config
from .prosign import _letters, fold_kd
from .synth import BLANK
from .svd_init import svd_student
from .teacher import load_teacher


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="third_party/deepcw-engine/model.onnx",
                    help="DeepCW's ONNX, or a checkpoint of ours (.pt, e.g. models/s3/h0/best.pt: a streaming "
                         "model run over the whole clip, whose chunk masks give the streaming output)")
    ap.add_argument("--kd-long", action="store_true",
                    help="the KL term on the long clips too (a .pt teacher with a short reach reads them; "
                         "DeepCW's 12 s window does not)")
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
    ap.add_argument("--pileup-frac", type=float, default=0.0,
                    help="fraction of operating-scene clips (pileups / QSOs, pileup.py); the teacher hears "
                         "the wanted station alone, the student the whole passband")
    ap.add_argument("--zerobeat-frac", type=float, default=0.0,
                    help="share of the operating-scene clips that are DX pileups at zero beat (most callers "
                         "within ~30 Hz, comparable strengths; inseparable overlaps teach no guess)")
    ap.add_argument("--zb-no-kd", action="store_true",
                    help="no KL term on zero-beat clips whose wanted station is masked (the teacher hears the "
                         "mix there, so its answer is ambiguous); they keep only the gated CTC label")
    ap.add_argument("--norm-causal", type=float, default=0.0,
                    help="share of clips whose student features use the streaming (past 6 s) noise reference")
    ap.add_argument("--norm-jitter-p", type=float, default=0.0,
                    help="share of clips whose student noise reference is scaled by exp(U(-j, j))")
    ap.add_argument("--norm-jitter", type=float, default=1.0, help="j above (natural log)")
    ap.add_argument("--prosign-tokens", action="store_true",
                    help="46 output classes: one token per run-together prosign (BK KN AR SK); "
                         "export folds them back to the 42-class contract")
    ap.add_argument("--farnsworth", type=float, nargs=2, default=None, metavar=("P", "MAX"),
                    help="share of synthetic clips with Farnsworth spacing and the largest stretch "
                         "(default 0.2 2.5, see synth.FARNSWORTH_P)")
    ap.add_argument("--channel-err", type=float, default=22.0,
                    help="skimmer channel view: tuning error up to +/- this many Hz (half the clips; the rest N(0,4))")
    ap.add_argument("--ctc-gate", type=float, default=None,
                    help="drop the CTC term for a clip when the teacher, hearing the teacher input (for pileup "
                         "clips: the wanted station alone), copies its label with CER above this (e.g. 0.3); "
                         "the KL term still applies, so unreadable clips teach 'unsure' instead of a guess")
    ap.add_argument("--ctc-gate-scope", choices=["pileup", "all"], default="pileup")
    ap.add_argument("--channel-synth", type=float, default=0.0,
                    help="share of ordinary (single-station) clips seen through a skimmer channel "
                         "(shift to 800 Hz + 40-100 Hz FIR, tuning error as --channel-err)")
    ap.add_argument("--long-frac", type=float, default=0.0,
                    help="share of batches of long channel recordings (transmissions with 1-15 s of noise "
                         "between them, synth.make_long_clip): CTC only, no teacher")
    ap.add_argument("--long-dur", type=float, default=36.0, help="length of those clips (s); > ~30 s covers "
                    "the stacked attention context of a streaming student")
    ap.add_argument("--long-carrier", type=float, default=0.0,
                    help="chance that a stretch of noise (3 s or more) in a long clip holds an unkeyed carrier, "
                         "labelled as nothing (synth.make_long_clip carrier_p; 0.5 tried)")
    ap.add_argument("--long-fading", type=float, default=0.0,
                    help="chance that a transmission in a long clip comes through Watterson fading (CCIR good, "
                         "moderate or poor; synth.make_long_clip fading_p)")
    ap.add_argument("--long-flutter", type=float, default=0.0,
                    help="share of those faded transmissions with auroral flutter instead (synth flutter_p)")
    ap.add_argument("--long-repeat", type=float, default=0.0,
                    help="chance that a word in a long clip is sent twice (R R, 5NN 5NN; synth repeat_p)")
    ap.add_argument("--channel-bp", type=float, default=0.8,
                    help="share of pileup clips seen as a skimmer channel (40-100 Hz, station at 800 Hz); "
                         "the rest through a ~500 Hz rig filter")
    ap.add_argument("--scene-mix", choices=["skimmer", "s3"], default="skimmer",
                    help="operating scenes for --pileup-frac: skimmer (dense pileups, pileup.SCENES) or "
                         "s3 (the CoreS3's SOTA/POTA activation: small pileups after our CQ, QSOs, an "
                         "empty channel; pileup.SCENES_S3)")
    ap.add_argument("--channel-bw", type=float, nargs=2, default=(40.0, 100.0), metavar=("LO", "HI"),
                    help="width range of the channel view, Hz (the CoreS3 uses 50)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    ap.add_argument("--compile-teacher", action="store_true",
                    help="torch.compile the teacher too (CUDA; check its output with scripts/verify_teacher.py --compile --amp bf16)")
    ap.add_argument("--compile-mode", default=None, choices=[None, "default", "reduce-overhead", "max-autotune-no-cudagraphs"],
                    help="torch.compile mode for --compile and --compile-teacher (reduce-overhead: CUDA graphs)")
    ap.add_argument("--mid-start", type=float, default=0.0,
                    help="share of synthetic clips that start 0.3-4 s into a transmission (the cut word unlabelled)")
    ap.add_argument("--compile-loss", action="store_true", help="torch.compile the features and the KL term too")
    ap.add_argument("--fused-adam", action="store_true", help="AdamW's fused CUDA kernel (fewer launches)")
    ap.add_argument("--teacher-amp", action="store_true", help="run the teacher under autocast too (default fp32)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--time-parts", type=int, default=0, metavar="N",
                    help="after 60 warm-up steps, time N steps by part without the profiler: the CPU's "
                         "time in each part and the GPU's (CUDA events, no waits added); print and stop")
    ap.add_argument("--profile", type=int, default=0, metavar="N",
                    help="after 50 warm-up steps, profile N steps (GPU and CPU time by part of the step), "
                         "write <out>/profile.txt and a trace, and stop")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--bn-recal", type=int, default=100,
                    help="before each eval, re-estimate the BatchNorm statistics of a copy of the EMA weights "
                         "on this many training batches; the copy is evaluated and saved (best.pt, stepN.pt). "
                         "The averaged running stats do not match the averaged weights: S1's fine-tunes lost "
                         "the first short letter of a transmission after a gap. 0 = off")
    ap.add_argument("--eval-clips", type=int, default=64)
    ap.add_argument("--eval-snrs", default="99,30,10,-10,-12,-14,-15,-16")
    ap.add_argument("--eval-w1aw", help="W1AW eval set (.npz from `deepcw_distill.w1aw build`); logged as w1aw_cer")
    ap.add_argument("--eval-w1aw-snrs", default="99,-10,-13", help="99 = clean recording")
    ap.add_argument("--eval-w1aw-min-wpm", type=float, default=12.0,
                    help="skip slower W1AW runs (10 wpm is Farnsworth code practice, not heard on the air)")
    ap.add_argument("--eval-w1aw-clips", type=int, default=256)
    ap.add_argument("--eval-pileup", type=int, default=0,
                    help="clips per operating-scene eval set (0 = off); logged as pileup")
    ap.add_argument("--resume")
    ap.add_argument("--eval-strong-clips", type=int, default=300,
                    help="clips in the +20 dB prosign-free slice used by the --clean-max gate")
    ap.add_argument("--select", choices=["strong", "gate"], default="strong",
                    help="best.pt: 'strong' = mean CER of the strong-signal slices (+0.02 x overall mean); "
                         "'gate' = overall mean, gated by --clean-max")
    ap.add_argument("--clean-max", type=float, default=0.3,
                    help="best.pt selection: a checkpoint whose CER on strong signals (synthetic >= 10 dB and "
                         "W1AW noise-free) exceeds this %% only wins if no checkpoint meets it")
    ap.add_argument("--keep-every", type=int, default=10_000,
                    help="also keep the EMA weights as step<N>.pt every this many steps (0 = off)")
    ap.add_argument("--init", help="start from these weights (a best.pt's EMA, or last.pt's model); fresh optimizer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


class PartTimer:
    """CPU time (perf_counter) and GPU time (CUDA events, which add no waits) of each part of a
    training step, averaged over the steps it is told to keep."""

    def __init__(self):
        self.rec, self.keep = [], False

    @contextlib.contextmanager
    def part(self, name):
        if not self.keep:
            yield
            return
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter(); e0.record()
        yield
        e1.record(); t1 = time.perf_counter()
        self.rec.append((name, t0, t1, e0, e1))

    def report(self, steps: int) -> str:
        torch.cuda.synchronize()
        cpu, gpu, n = {}, {}, {}
        for name, t0, t1, e0, e1 in self.rec:
            cpu[name] = cpu.get(name, 0.0) + (t1 - t0) * 1e3
            gpu[name] = gpu.get(name, 0.0) + e0.elapsed_time(e1)
            n[name] = n.get(name, 0) + 1
        starts = [t0 for name, t0, *_ in self.rec if name == "step"]
        wall = (starts[-1] - starts[0]) * 1e3 / (len(starts) - 1)
        lines = [f"wall {wall:.1f} ms/step ({1e3 / wall:.2f} it/s) over {len(starts)} steps; "
                 f"per step: CPU ms in the part (includes its waits) | GPU ms from the part's start to end on the stream"]
        for name in cpu:
            lines.append(f"  {name:20s} cpu {cpu[name] / n[name]:7.2f}   gpu {gpu[name] / n[name]:7.2f}   ({n[name] / len(starts):.2f} a step)")
        return "\n".join(lines)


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


@torch.no_grad()
def recalibrate_bn(model: torch.nn.Module, batches, device, peak_floor: float = 1e-3, n: int = 50) -> int:
    """Re-estimate BatchNorm running statistics for *these* weights (e.g. the EMA weights,
    which otherwise carry the raw student's running stats) from `n` training batches.
    Cumulative average (momentum=None); dropout stays off. Returns the number of BN layers."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return 0
    was = model.training
    model.eval()
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
        m.train()
    for i, batch in enumerate(batches):
        if i >= n:
            break
        model(spectrogram(batch["audio"].to(device), peak_floor))
    for m, mom in zip(bns, saved):
        m.momentum = mom
    model.train(was)
    if not was:
        model.eval()
    return len(bns)


SPACE = 40   # synth.CHARS.index(" ")
_PS1, _PS2 = _letters(0), _letters(1)


def teacher_can_copy(t_lp: torch.Tensor, targets: torch.Tensor, lengths: torch.Tensor, max_cer: float,
                     check: torch.Tensor | None = None) -> torch.Tensor:
    """Per clip: does the teacher's greedy output match the label within max_cer (char edit
    distance / label length)? Empty labels, and clips not selected by `check`, count as
    copyable (the edit distance runs in Python, so only check the clips that need it)."""
    sel = torch.ones(len(lengths), dtype=torch.bool) if check is None else check.cpu()
    ids = t_lp[sel.to(t_lp.device)].argmax(-1).cpu().numpy() if sel.any() else []
    it = iter(ids)
    out, off = [], 0
    tg = targets.tolist()
    for n, want in zip(lengths.tolist(), sel.tolist()):
        ref = tg[off:off + n]
        off += n
        if any(k > BLANK for k in ref):        # prosign token -> its two letters, as the teacher writes it
            ref = [c for k in ref for c in ((_PS1[k - BLANK - 1], _PS2[k - BLANK - 1]) if k > BLANK else (k,))]
            n = len(ref)
        if not want:
            out.append(True)
            continue
        row = next(it)
        hyp, prev = [], -1
        for k in row:
            if k != prev and k != BLANK and not (k == SPACE and (not hyp or hyp[-1] == SPACE)):
                hyp.append(int(k))
            prev = k
        while hyp and hyp[-1] == SPACE:
            hyp.pop()
        if n == 0:
            out.append(True)
            continue
        d = list(range(len(hyp) + 1))
        for i in range(1, n + 1):
            p, d[0] = d[0], i
            for j in range(1, len(hyp) + 1):
                p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ref[i - 1] != hyp[j - 1]))
        out.append(d[len(hyp)] / n <= max_cer)
    return torch.tensor(out, dtype=torch.bool)


@torch.no_grad()
def evaluate_pileup(model, sets, device, amp_dtype, teacher_cache, teacher, peak_floor=1e-3):
    """Scene sets -> score dicts (pileup.score). The teacher is scored once on the mixture
    and on the wanted station alone (its upper bound without interference)."""
    from .pileup import score

    def run(m, audio, amp):
        hyps = []
        for i in range(0, len(audio), 16):
            x = spectrogram(torch.from_numpy(audio[i:i + 16]).to(device), peak_floor)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp and amp_dtype is not None):
                lp = m(x)
            hyps += [greedy(o) for o in lp.float().cpu().numpy()]
        return hyps

    model.eval()
    res = {}
    for name, (mix, alone, refs, clips) in sets.items():
        res[name] = score(run(model, mix, True), refs, clips)
        if name not in teacher_cache:
            teacher_cache[name] = {"mix": score(run(teacher, mix, False), refs, clips),
                                   "alone": score(run(teacher, alone, False), refs, clips)}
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
                      attn_left=a.attn_left, attn_right=a.attn_right, chunk=a.chunk, left_chunks=a.left_chunks,
                      num_classes=46 if a.prosign_tokens else None)
    if a.teacher.endswith(".pt"):
        from .export import load_checkpoint
        teacher = load_checkpoint(a.teacher)
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher = teacher.to(device)
    else:
        teacher = load_teacher(a.teacher).to(device)
    if a.kd_long and not a.teacher.endswith(".pt"):
        raise SystemExit("--kd-long needs a .pt teacher (DeepCW cannot read the long clips)")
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

    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.98),
                            **({"fused": True} if a.fused_adam else {}))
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

    elif a.init:
        ck = torch.load(a.init, map_location="cpu")
        sd = dict(ck.get("ema", ck.get("model")))
        n_new = cfg.num_classes - sd["classifier.weight"].shape[0]
        if n_new > 0:
            # new prosign classes start as a weak copy of their first letter's row
            from .prosign import _letters
            first = torch.tensor(_letters(0))
            sd["classifier.weight"] = torch.cat([sd["classifier.weight"], sd["classifier.weight"][first]])
            sd["classifier.bias"] = torch.cat([sd["classifier.bias"], sd["classifier.bias"][first] - 4.0])
        own = student.state_dict()
        sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        fresh = [k for k in own if k not in sd]
        student.load_state_dict(sd, strict=not fresh)
        ema.load_state_dict(student.state_dict())
        print(f"init from {a.init} (step {ck.get('step', '?')})" + (f"; {len(fresh)} tensors fresh" if fresh else ""))

    if a.prosign_tokens:             # labels: one id per run-together prosign
        from . import synth as _synth
        _synth.USE_PROSIGN_TOKENS = True
    if a.farnsworth is not None:     # set before the DataLoader forks its workers
        from . import synth as _synth
        _synth.FARNSWORTH_P, _synth.FARNSWORTH_MAX = a.farnsworth
    from . import synth as _synth2
    _synth2.MID_START_P = a.mid_start               # set before the DataLoader forks its workers

    # dynamic=False: batches come in 3 clip lengths only; one static graph each is faster than
    # the dynamic-shape graph dynamo would switch to on the second length
    fwd = torch.compile(student, dynamic=False, mode=a.compile_mode) if a.compile else student
    durations = [float(x) for x in a.durations.split(",")]
    loader = DataLoader(CWBatches(a.batch, durations, seed=a.seed + step, real_dir=a.real_dir, real_frac=a.real_frac,
                                  pileup_frac=a.pileup_frac, channel_bp=a.channel_bp, channel_synth=a.channel_synth,
                                  channel_err=a.channel_err, long_frac=a.long_frac, long_dur=a.long_dur, long_carrier=a.long_carrier, long_fading=a.long_fading, long_flutter=a.long_flutter, long_repeat=a.long_repeat,
                                  zerobeat_frac=a.zerobeat_frac, scene_mix=a.scene_mix,
                                  channel_bw=tuple(a.channel_bw)),
                        batch_size=None, num_workers=a.workers, pin_memory=device.type == "cuda",
                        persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers > 0 else None)
    eval_set = fixed_eval_set(a.eval_clips, [float(s) for s in a.eval_snrs.split(",")])
    # extra slices: many strong clips for the selection gate (no prosigns), run-together
    # prosigns as on the air, and fast senders
    from . import synth as _s
    ends = [["5NN", "BK"], ["R", "TU", "5NN", "BK"], ["TU", "73", "SK"], ["R", "TU", "KN"], ["73", "AR"],
            ["BK", "TU", "5NN", "BK"], ["DE", "JA1ZZZ", "KN"]]
    extra_sets = {"strong": fixed_eval_set(a.eval_strong_clips, [20.0], seed=777),
                  "prosign": fixed_eval_set(64, [10.0, -10.0], seed=778, prosigns=True,
                                            texts=lambda r: [_s.callsign(r)] + list(ends[int(r.integers(len(ends)))])),
                  "fast": fixed_eval_set(64, [99.0, 10.0], seed=779, wpm=(35.0, 40.0))}
    teacher_extra: dict = {k: {} for k in extra_sets}
    teacher_cer: dict = {}
    w1aw_set, teacher_w1aw = None, {}
    if a.eval_w1aw:
        from .w1aw import load_eval
        w1aw_set = load_eval(a.eval_w1aw, [float(s) for s in a.eval_w1aw_snrs.split(",")],
                             max_clips=a.eval_w1aw_clips, wpm=(a.eval_w1aw_min_wpm, 1000.0))
    pileup_set, teacher_pileup = None, {}
    if a.eval_pileup:
        from .pileup import fixed_pileup_set
        pileup_set = fixed_pileup_set(a.eval_pileup)
        # the same scenes as a skimmer channel: 50 Hz filter, station at 800 Hz, exact tuning
        from .channel import channel_view
        from .synth import _normalise
        for name in ["dense6", "dense10", "strong", "weak", "empty", "zb3", "zb10"]:
            mix, alone, refs, clips = pileup_set[name]
            f = [next((s.f0 for s in c.stations if s.target), 700.0) for c in clips]
            view = lambda xs: np.stack([_normalise(channel_view(x, g, 50.0)) for x, g in zip(xs, f)])
            pileup_set[name + "_bp50"] = (view(mix), view(alone), refs, clips)
    log = open(out / "log.jsonl", "a")

    ema_p, stu_p = list(ema.parameters()), list(student.parameters())
    pairs = list(zip(ema.buffers(), student.buffers()))
    ema_bf = [be for be, _ in pairs if be.is_floating_point()]
    stu_bf = [bs for be, bs in pairs if be.is_floating_point()]
    ema_bi = [(be, bs) for be, bs in pairs if not be.is_floating_point()]
    # the training batches only (evals feed the teacher other lengths: it stays eager there)
    t_fwd = torch.compile(teacher, dynamic=False, mode=a.compile_mode) if a.compile_teacher else teacher
    # features and the KL term fused too (default mode: their outputs live across the other graphs)
    D = a.kd_delay

    def _kd(s_lp, t_lp, mask):
        # a 42-class teacher (DeepCW): prosign tokens folded onto their first letter; a 46-class
        # one (ours) teaches them as they are
        s_k = fold_kd(s_lp) if t_lp.shape[-1] != s_lp.shape[-1] else s_lp
        if D > 0:
            return kd_loss(s_k[:, D:], t_lp[:, :-D], a.tau, a.blank_weight, mask[:, D:])
        return kd_loss(s_k, t_lp, a.tau, a.blank_weight, mask)
    comp = (lambda f: torch.compile(f, dynamic=False)) if a.compile_loss else (lambda f: f)
    feat, feat_train, kd_fn = comp(spectrogram), comp(spectrogram_train), comp(_kd)
    # with fused AdamW the non-finite check runs on the GPU (no wait each step)
    branchless = a.fused_adam and device.type == "cuda" and amp_dtype != torch.float16
    nonfinite_t = torch.zeros((), dtype=torch.long, device=device)
    t0 = time.time()
    nonfinite = 0
    student.train()
    prof, sec = None, (lambda name: contextlib.nullcontext())
    timer = None
    if a.time_parts:
        timer = PartTimer()
        sec = timer.part
        timer_start, timer_end = step + 60, step + 60 + a.time_parts
    if a.profile:
        from torch.profiler import ProfilerActivity, profile as _profile, record_function, schedule
        prof = _profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                        schedule=schedule(wait=50, warmup=5, active=a.profile, repeat=1))
        prof.start()
        sec = record_function
        prof_end = step + 55 + a.profile
    loader_it = iter(loader)    # also feeds the BN re-estimate at each eval
    for batch in loader_it:
        if step >= a.steps or (prof is not None and step >= prof_end):
            break
        if timer is not None:
            timer.keep = timer_start <= step <= timer_end      # one more "step" start for the wall time
            if step > timer_end:
                print(timer.report(a.time_parts))
                return
        _step_ctx = sec("step"); _step_ctx.__enter__()
        if a.compile_mode == "reduce-overhead":
            torch.compiler.cudagraph_mark_step_begin()     # last step's graph outputs may be reused
        _s = sec("features"); _s.__enter__()
        audio = batch["audio"].to(device, non_blocking=True)
        x_ref = feat(audio, a.peak_floor)            # the teacher always gets the reference features
        x = feat_train(audio, a.peak_floor, a.norm_causal, a.norm_jitter_p, a.norm_jitter) \
            if a.norm_jitter_p or a.norm_causal else x_ref
        _s.__exit__(None, None, None)
        is_long = bool(batch.get("long", False))   # long recordings: beyond the teacher's 12 s window, CTC only
        if not is_long or a.kd_long:
            with sec("teacher"), torch.no_grad(), torch.autocast(device.type, dtype=amp_dtype,
                                                 enabled=a.teacher_amp and amp_dtype is not None):
                x_t = feat(batch["teacher_audio"].to(device, non_blocking=True), a.peak_floor) \
                    if "teacher_audio" in batch else x_ref
                t_lp = t_fwd(x_t).float()
                if a.compile_mode == "reduce-overhead":
                    t_lp = t_lp.clone()        # a CUDA graph's output: the student's graph may reuse it
        with sec("student_fwd"), torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            s_lp = fwd(x).float()
        snr = batch["snr"].to(device, non_blocking=True)
        # NaN SNR (real audio) compares False, so real clips always keep the KL term.
        kd_mask = torch.ones_like(snr) if a.kd_max_snr is None else (~(snr > a.kd_max_snr)).float()
        kd_mask = kd_mask[:, None].expand(-1, s_lp.shape[1])
        if "kd_skip" in batch:
            # no KL over run-together prosigns (the teacher misreads about a third of them):
            # student frames from 0.1 s before the prosign to 0.25 s + kd-delay after it
            sk = batch["kd_skip"].to(device, non_blocking=True)                              # [B, K, 2] seconds, -1 = none
            tt = torch.arange(s_lp.shape[1], device=device) * 0.03
            on = (sk[..., :1] >= 0) & (tt >= sk[..., :1] - 0.1) & (tt <= sk[..., 1:] + 0.25 + 0.03 * a.kd_delay)
            kd_mask = kd_mask * (~on.any(1)).float()
        if a.zb_no_kd and "no_kd" in batch:
            kd_mask = kd_mask * (~batch["no_kd"].to(device)).float()[:, None]
        if is_long and not a.kd_long:
            kd = torch.zeros((), device=device)
        else:
            with sec("kd_loss"):
                kd = kd_fn(s_lp, t_lp, kd_mask)
        _s = sec("ctc_loss_and_gate"); _s.__enter__()
        ctc = torch.zeros((), device=device)
        gated = 0
        if a.alpha > 0 and bool(batch["labeled"].any()):     # the CPU copy: no wait for the GPU
            # indices and lengths on the CPU: ctc_loss reads the lengths there anyway, and a GPU
            # tensor would make it (and nonzero) wait for the GPU every step
            idx = batch["labeled"].nonzero().squeeze(1)
            tl = batch["target_lengths"]
            tl_l = tl[batch["labeled"]]
            # targets are concatenated only for labeled clips, in order
            per = F.ctc_loss(s_lp[idx.to(device, non_blocking=True)].transpose(0, 1),
                             batch["targets"].to(device, non_blocking=True),
                             torch.full((len(idx),), s_lp.shape[1], dtype=torch.long),
                             tl_l, blank=BLANK, zero_infinity=True, reduction="none")
            per = per / tl_l.clamp(min=1).to(device, non_blocking=True)
            if a.ctc_gate is not None and not is_long:
                check = batch["pileup"][batch["labeled"]] if a.ctc_gate_scope == "pileup" else None
                keep = teacher_can_copy(t_lp[idx], batch["targets"], tl_l, a.ctc_gate, check)
                gated = int((~keep).sum())
                keep = keep.to(device).float()
                ctc = (per * keep).sum() / keep.sum().clamp(min=1.0)
            else:
                ctc = per.mean()
        loss = ctc if is_long and not a.kd_long else a.alpha * ctc + (1 - a.alpha) * kd
        _s.__exit__(None, None, None)

        opt.zero_grad(set_to_none=True)
        with sec("backward"):
            scaler.scale(loss).backward()
        _s = sec("optimizer_ema"); _s.__enter__()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
        if branchless:
            # the same as below without waiting for the GPU: fused AdamW skips the update (and
            # its step count) when found_inf is 1; BN statistics go back to the EMA's on a bad
            # step; the count is read with the log line
            ok = torch.isfinite(loss) & torch.isfinite(gn)
            opt.found_inf = (~ok).float()
            scaler.step(opt); scaler.update(); sched.step()
            nonfinite_t += ~ok
            with torch.no_grad():
                for be, bs in zip(ema_bf, stu_bf):
                    bs.copy_(torch.where(ok, bs, be))
                torch._foreach_lerp_(ema_p, stu_p, 1 - a.ema)   # params unchanged on a bad step
                if ema_bf:
                    torch._foreach_lerp_(ema_bf, stu_bf, 1 - a.ema)
                for be, bs in ema_bi:
                    be.copy_(bs)
        elif not bool(torch.isfinite(loss) & torch.isfinite(gn)):
            # a non-finite step would poison the weights for good: skip it, and undo the
            # BatchNorm statistics that this forward pass already updated
            nonfinite += 1
            opt.zero_grad(set_to_none=True)
            scaler.update()     # fp16: lowers the scale (and clears unscale_'s record); no-op otherwise
            sched.step()
            with torch.no_grad():
                for be, bs in zip(ema.buffers(), student.buffers()):
                    bs.copy_(be)
            if nonfinite > 200:
                raise RuntimeError("more than 200 non-finite steps")
        else:
            scaler.step(opt); scaler.update(); sched.step()
            with torch.no_grad():
                # one kernel per group, not one per tensor (the step is launch-bound: a small model)
                torch._foreach_lerp_(ema_p, stu_p, 1 - a.ema)
                # BN running stats are averaged like the weights: copying the student's (which follow
                # only the last ~10 batches) next to EMA weights made clean-signal evals jump 0.2 -> 4 %
                if ema_bf:
                    torch._foreach_lerp_(ema_bf, stu_bf, 1 - a.ema)
                for be, bs in ema_bi:
                    be.copy_(bs)
        _s.__exit__(None, None, None)
        _step_ctx.__exit__(None, None, None)
        step += 1
        if prof is not None:
            prof.step()
            if step == prof_end:
                torch.cuda.synchronize() if device.type == "cuda" else None
                prof.stop()
                out.mkdir(parents=True, exist_ok=True)
                ka = prof.key_averages()
                txt = ka.table(sort_by="self_device_time_total", row_limit=40)
                parts = [e for e in ka if e.key in ("step", "features", "teacher", "student_fwd", "kd_loss",
                                                    "ctc_loss_and_gate", "backward", "optimizer_ema")]
                summ = "\n".join(f"{e.key:20s} cpu {e.cpu_time_total / 1e3 / a.profile:8.2f} ms/step   "
                                  f"device {e.device_time_total / 1e3 / a.profile:8.2f} ms/step" for e in parts)
                (out / "profile.txt").write_text(summ + "\n\n" + txt)
                prof.export_chrome_trace(str(out / "trace.json"))
                print(summ)
                print(txt)
                return

        if step % 100 == 0:
            if branchless:
                nonfinite = int(nonfinite_t)
                if nonfinite > 200:
                    raise RuntimeError("more than 200 non-finite steps")
            el = time.time() - t0
            print(f"step {step} loss {loss.item():.4f} kd {kd.item():.4f} ctc {ctc.item():.4f} "
                  + (f"gated {gated} " if a.ctc_gate is not None else "") +
                  f"gn {gn.item():.2f} lr {sched.get_last_lr()[0]:.2e} {100 / el:.2f} it/s"
                  + (f" nonfinite {nonfinite}" if nonfinite else ""), flush=True)
            t0 = time.time()
        if step % a.eval_every == 0 or step == a.steps:
            # the model to evaluate and ship: the EMA weights with BN statistics of their own
            # (last.pt keeps the running average, which the next steps continue)
            ev = ema
            if a.bn_recal:
                ev = copy.deepcopy(ema)
                recalibrate_bn(ev, itertools.islice(loader_it, a.bn_recal), device, a.peak_floor, n=a.bn_recal)
            res = evaluate(ev, eval_set, device, amp_dtype, teacher_cer, teacher, a.peak_floor)
            mean = float(np.mean(list(res.values())))
            row = {"step": step, "student_cer": res, "teacher_cer": teacher_cer, "mean": mean}
            clean = [v for k, v in res.items() if float(k) >= 10]
            for k, es in extra_sets.items():
                row[f"{k}_cer"] = evaluate(ev, es, device, amp_dtype, teacher_extra[k], teacher, a.peak_floor)
                row[f"{k}_teacher_cer"] = teacher_extra[k]
            clean += list(row["strong_cer"].values())
            if w1aw_set is not None:
                row["w1aw_cer"] = evaluate(ev, w1aw_set, device, amp_dtype, teacher_w1aw, teacher, a.peak_floor)
                row["w1aw_teacher_cer"] = teacher_w1aw
                clean += [v for k, v in row["w1aw_cer"].items() if float(k) >= 90]
            # Selection score: the mean CER is dominated by the weakest SNRs, so it happily trades
            # away strong-signal accuracy (seen on st96 after ~110k steps). Gate on strong signals.
            row["clean_cer"] = max(clean) if clean else 0.0
            row["clean_mean"] = float(np.mean(clean)) if clean else 0.0
            if a.select == "strong":
                # an error on a strong signal is worse than a miss on a weak one (the user's call):
                # rank by the strong-signal slices, the weak-signal mean only breaks near-ties
                score = row["clean_mean"] + 0.02 * mean
            else:
                score = mean + (100.0 if row["clean_cer"] > a.clean_max else 0.0)
            row["score"] = score
            if pileup_set is not None:
                row["pileup"] = evaluate_pileup(ev, pileup_set, device, amp_dtype, teacher_pileup, teacher, a.peak_floor)
                row["pileup_teacher"] = teacher_pileup
            print("eval", json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n"); log.flush()
            ck = {"model": student.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                  "sched": sched.state_dict(), "step": step, "best": min(best, score),
                  "config": cfg.to_dict(), "preset": a.preset}
            torch.save(ck, out / "last.pt")
            # at the first eval at or past each multiple of keep_every (evals need not divide it)
            if a.keep_every and step // a.keep_every > (step - a.eval_every) // a.keep_every:
                torch.save({"ema": ev.state_dict(), "config": cfg.to_dict(), "step": step, "cer": res},
                           out / f"step{step}.pt")
            if score < best:
                best = score
                torch.save({"ema": ev.state_dict(), "config": cfg.to_dict(), "step": step, "cer": res}, out / "best.pt")
                print(f"  new best: mean CER {mean:.2f}%, strong-signal CER {row['clean_cer']:.2f}%", flush=True)


if __name__ == "__main__":
    main()
