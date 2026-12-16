# Plan: faster training on ROCm (RX 7900 XTX)

Status: stopped 2026-12-17. Check 3 (speed) was run first and showed no gain, so the
correctness checks were not run and the switch is off by default (`DEEPCW_FAST_CONV=1` turns
it on). See section 6.

## 1. Where the time goes

st96x4 on the S3 recipe (`models/s3/finetune.sh`, `--init models/s3/s3d96/best.pt`),
batch 64, torch 2.9.1 + ROCm 7.2.1.

| Flags | it/s |
|---|---|
| defaults | 8.1 |
| `--teacher-amp` | 11.8 |
| + `--fused-adam` | 12.1 |
| `--teacher-amp --compile --compile-teacher --fused-adam` | **14.3** |
| the same + `--compile-mode reduce-overhead` (HIP graphs) | 10.7 |

The step is bound by GPU work (8 to 22 workers and batch 128 change nothing). In
`--time-parts 200` the backward takes 32 ms of GPU time and the teacher's forward 17 ms of a
69.5 ms step. By `--profile`, convolutions take about 26 of the GPU's 54 ms: their backward
14.8 ms, the frontend convs' forward 6.3 ms, the depthwise convs' forward 5.0 ms. MIOpen runs
these small convs on naive kernels or one im2col per clip.

Microbenchmarks of those convs alone (batch 64, 12 s clips, bf16):

| Conv | MIOpen | Rewritten |
|---|---|---|
| student frontend weight gradients (3 layers) | 11.1 ms | 1.9 ms (one GEMM each) |
| teacher depthwise k17 forward, per layer (6) | 0.83 ms | 0.08 ms (shift-sum, compiled) |
| student depthwise k15 forward + backward, per layer (4) | 1.74 ms | 0.78 ms |

The step will save less than these 17 ms add up to (shorter clips in the recipe, convs
faster inside the step than alone, the CPU's own ~52 ms a step). Check 3 measures it.

## 2. Tried and ruled out

| Change | it/s (base 14.3) | Why it does not help |
|---|---|---|
| HIP graphs (`reduce-overhead`) | 10.7 | slower on ROCm; launches are not the limit |
| No per-step wait for the GPU (async CTC gate, no `.item()`) | 12.7 | slower; the waits overlap GPU work |
| Frontend forward as one GEMM over stacked slices | 14.1 | the forward was not the slow part |
| `cudnn.benchmark`, fp16, channels_last, fp32, `MIOPEN_FIND_MODE=NORMAL` | 14.4 / 14.5 / – / slower / – | MIOpen keeps the same kernels |
| More workers, larger batch | 14.0–14.4 / same clips/s | not data- or launch-bound |

## 3. The changes (`deepcw_distill/model.py`)

They change how a gradient or an activation is computed, not what is computed. Module
structure and parameter names stay, so checkpoints, the teacher mapping, `StreamingStep`,
export and the `.dcwt` files are untouched: the new code runs only under the gate below,
which eager runs, evaluations and export (`dynamo=False`, eval mode) never meet.

- **Gate**: `DEEPCW_FAST_CONV` (`auto`, the default, is on with a ROCm build of torch; `1`;
  `0`), read once at import, replacing `DEEPCW_DW_SHIFT`; and `torch.compiler.is_compiling()`;
  and a GPU input.
- **Frontend Conv2d** (`_Conv2dGemmWGrad`): forward and input gradient are `F.conv2d` and
  `conv2d_input` on the input and weight cast to the autocast dtype, so the output is
  bit-identical; the weight gradient is one `mm` over (batch, positions) of the 9 shifted
  slices, returned in fp32.
- **Depthwise Conv1d of at most 17 taps** (`_depthwise_shift_sum`), teacher included: weight
  and bias cast to the activations' dtype, so it returns bf16 like the Conv1d under autocast
  (the old version returned fp32). `st120c`'s 48-64 tap conv mixer keeps the Conv1d.

## 4. Checks

Each path runs in its own process (`DEEPCW_FAST_CONV=0` and `=1`), since the switch is read at
import. Only cases that run different code are checked: the teacher (non-causal, k17, folded
bias, forward only), one causal student (`st96x4`: k15, gradients) and `st120c` (must keep its
Conv1d). Other presets run the same code as one of these; clip length changes shapes, not code,
so 4 and 12 s are enough.

1. **Ops** (`scripts/check_fast_conv.py`): compiled, bf16 autocast. Bar: the same output dtype
   as the old path; output and every parameter's gradient no further from an fp32 eager
   reference than the old path's ×1.2.
2. **Compiled teacher** (`scripts/verify_teacher.py --compile --amp bf16`, 4, 8, 12 s). Bar:
   against the fp32 teacher, argmax agreement and mean KL no worse with `=1` than with `=0`.
3. **Speed**: `--time-parts 200` with the 14.3 it/s flags, `=0` against `=1`; section 1's
   table updated.
4. **The NaN**: the old fp32 shift-sum gave NaN or huge gradients for `st96` compiled on ROCm
   on about 1 step in 5. 5,000 steps of `st96` from scratch, compiled, S3 flags (with
   `--fused-adam` a bad step is skipped silently, so read the log's `nonfinite` count). Bar: 0.
   If it fails, the shift-sum gets an explicit backward in an `autograd.Function`.

Then `training.md` section 9 (en, ja), `docs/ja/notes.md` (which documents `DEEPCW_DW_SHIFT`)
and this plan's status are updated.

## 5. Not in this plan

Separate tasks found while planning, not needed for the convs:
- `models/s3/finetune.sh` uses `--compile-mode reduce-overhead`, slower on ROCm (10.7 against
  14.3 it/s).
- `training.md` section 9 says `--compile` gave non-finite losses for `st120la` on ROCm, yet
  `runs/s3_L2` was trained compiled on ROCm. Check 4 runs compiled and bears on it, but the
  note is about the plain path.

## 6. Result (2026-12-17)

- **Compile hang, teacher only.** With the switch on, `--compile-teacher` never finished: under
  `no_grad` nothing saves the GLU's output, so Inductor recomputed it inside each of the 17
  taps of the shift-sum. Of the four block-size variants Inductor builds for that kernel, the
  largest had 5 MB of LLVM IR and AMD's backend had not finished it after 10 minutes. Found by
  reading Inductor's cache (`/tmp/torchinductor_$USER/triton/0/*/*.llir`). In training the
  GLU output is saved for the backward, so the students' kernels stay small (one st96x4
  ConvModule: forward compile 49 s against 14 s, backward the same). The gate now also needs
  grad mode.
- **Speed** (`--time-parts 200`, the 14.3 it/s flags, run back to back): `=1` 14.18 it/s,
  `=0` 14.30 it/s; the backward's GPU time 33.3 against 32.6 ms. The microbenchmarks' savings
  (section 1) do not show up in the step; why was not studied, since the ceiling did not
  justify it.
- A first `=0` run right after the GPU had been lost gave 11.9 it/s (backward 46 ms); later
  runs gave 14.3 again.
