# Plan: faster training on ROCm (RX 7900 XTX)

Status: planned 2026-12-17, not implemented. The measurements below are what the plan
rests on; the tools that took them (`train.py --time-parts`, `--profile`) are committed.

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

- Data supply is not the limit: 8, 14, 20 and 22 workers all give 14.0 to 14.4 it/s.
- The step is bound by GPU work: batch 128 gives the same clips per second as 64
  (about 880 against 915), and `--time-parts 200` shows the GPU busy for the whole step:

  | Part of the step | CPU ms | GPU ms |
  |---|---|---|
  | features | 18.0 | 5.2 |
  | teacher forward | 6.8 | 17.3 |
  | student forward | 5.7 | 9.2 |
  | KL (CPU waits here) | 15.3 | 0.9 |
  | CTC and gate | 3.1 | 3.0 |
  | backward | 16.0 | 32.2 |
  | optimiser and EMA | 2.8 | 0.5 |
  | **whole step (wall)** | **69.5** | |

- By the op that launched them (`--profile`), convolutions take about 26 of the GPU's
  54 ms: `convolution_backward` 14.8 ms (1,105 kernels), the frontend convs' forward
  6.3 ms, the depthwise convs' forward 5.0 ms. MIOpen runs these small convs on its
  naive kernels or one im2col per clip.

Microbenchmarks of those convs alone (batch 64, 12 s clips, bf16, compiled where marked):

| Conv | MIOpen now | Rewritten | Error against fp32 (now / rewritten) |
|---|---|---|---|
| student frontend 1→16, weight gradient | 6.30 ms | 0.23 ms (batched GEMM) | 1e-2 / 2e-3 |
| student frontend 16→32, weight gradient | 2.83 ms | 0.77 ms | 2e-2 / 2e-3 |
| student frontend 32→48, weight gradient | 1.97 ms | 0.90 ms | 2e-2 / 2e-3 |
| teacher depthwise k17, forward, per layer (6) | 0.83 ms | 0.08 ms (shift-sum, compiled) | both at bf16 rounding (max diff 0.019) |
| student depthwise k15, forward + backward, per layer (4) | 1.74 ms | 0.78 ms | both at bf16 rounding (0.017) |

The frontend's forward and input gradient are already reasonable on MIOpen (1.0 to 1.6 ms
a layer) and stay as they are.

Expected saving: 9.2 ms (frontend weight gradients) + 4.5 ms (teacher depthwise) + 3.8 ms
(student depthwise) = about 17 ms of the 69.5, so 52 to 56 ms a step, 18 to 19 it/s
(+25 to 35%). The microbenchmarks run each conv alone, so the gain inside the step may be
smaller; the step is measured again after each change.

## 2. Tried and ruled out

| Change | it/s (base 14.3) | Why it does not help |
|---|---|---|
| HIP graphs (`reduce-overhead`) | 10.7 | slower on ROCm; launches are not the limit |
| No per-step wait for the GPU (async CTC gate, no `.item()`) | 12.7 | slower; the waits overlap GPU work that is the limit anyway |
| Frontend forward as one GEMM over stacked slices | 14.1 | the forward was not the slow part; the weight gradient is |
| `cudnn.benchmark`, fp16, channels_last, fp32, `MIOPEN_FIND_MODE=NORMAL` | 14.4 / 14.5 / – / slower / – | MIOpen keeps the same kernels |
| More workers, larger batch | 14.0–14.4 / same clips/s | not data- or launch-bound |

## 3. The changes (all in `deepcw_distill/model.py`)

Both change how a gradient or an activation is computed, never what is computed. Module
structure, parameter names and shapes stay, so existing checkpoints (`models/s3/`,
`runs/`), the teacher mapping (`teacher.py`), export, `StreamingStep` and the `.dcwt`
files are unaffected. No model needs retraining.

1. **Frontend Conv2d weight gradient as a batched GEMM.** A `torch.autograd.Function`
   used by `Frontend.forward` in training: its forward and input gradient call the same
   MIOpen convolution as now (`F.conv2d`, `torch.nn.grad.conv2d_input`), so the forward
   output is bit-identical; its weight gradient takes the 9 strided slices of the input
   (after the padding the layer uses), stacks them to `[B, C·9, H'·W']`, multiplies by
   the output gradient `[B, O, H'·W']` with one `bmm`, and sums over the batch in fp32.
   It must work under `torch.compile` and autocast (save the input in its autocast dtype;
   return the weight gradient in the weight's dtype).
2. **Depthwise conv as a compiled shift-sum, teacher included.** `_depthwise_shift_sum`
   exists already (off, `DEEPCW_DW_SHIFT`), training only. Use it for the student in
   training and for the teacher's forward under `no_grad` (eval mode); keep the Conv1d
   for ONNX export (`torch.onnx.is_in_onnx_export()`), on CPU, and in `StreamingStep`
   (which calls `depthwise` directly and is untouched).
   - Its known problem: on ROCm under `torch.compile` it gave NaN or huge gradients for
     st96 on about 1 step in 5 (an older torch; not st96la; not eager). The teacher's
     forward has no backward, so this cannot affect it. For the student, first test it
     as it is on torch 2.9.1 (step 4 below); if it recurs, give the shift-sum an explicit
     backward in an `autograd.Function` (input gradient = shift-sum with the taps
     reversed; weight gradient = for each tap, the sum over batch and time of output
     gradient × shifted input in fp32), so Inductor no longer derives the backward.
3. **One switch.** `DEEPCW_FAST_CONV` = `auto` (default: on when `torch.version.hip` is
   set, off on CUDA and CPU), `1` or `0`. It replaces `DEEPCW_DW_SHIFT`. On CUDA, cuDNN
   has fast kernels for these convs, so the rewrite may gain nothing or lose; it stays
   off there until measured on the RTX 4060 (`--time-parts`, a few minutes).
4. **ROCm flags in the scripts.** `models/s3/finetune.sh` and `models/s3/*/cmd.sh` use
   `--compile-mode reduce-overhead` and 14 workers, which suit the RTX 4060; on ROCm drop
   `reduce-overhead` (10.7 against 14.3 it/s) and use 8 workers.

## 4. Checks, each short

1. **Op level** (a script, seconds): for the teacher, st96x4, st120la and st96la_c on
   random input, forward outputs equal (frontend bit-identical; depthwise within bf16
   rounding), and every parameter's gradient compared with an fp32 Conv reference: the
   new path's relative error no larger than the current path's.
2. **Contracts unchanged**: `scripts/verify_teacher.py` on the GPU; `scripts/check_streaming.py`
   for st96x4; exporting `models/s3/s3d96/best.pt` gives the same ONNX bytes as before.
3. **Speed**: `--time-parts 200` with the 14.3 it/s flags, before and after each of
   changes 1 and 2, the table of section 1 filled in again.
4. **Training equivalence and the NaN**: 2,000 steps of the S3 recipe from
   `models/s3/s3d96/best.pt`, same seed, old and new path: loss at steps 500/1000/2000
   within the run-to-run spread, and the eval CERs at step 2000 the same within noise.
   Then 5,000 steps of `st96` from scratch with `--compile` (the case that gave NaN):
   no non-finite step.
5. Results and the new switch go into `training.md` (section 9) and its Japanese
   translation; this plan is then deleted or marked done.
