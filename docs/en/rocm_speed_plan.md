# Plan: faster training on ROCm (RX 7900 XTX)

Status: planned 2026-12-17, revised the same day after an independent review; not implemented. The measurements below are what the plan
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
| teacher depthwise k17, forward, per layer (6) | 0.83 ms | 0.08 ms (shift-sum, compiled) | max diff 0.019 against the Conv1d |
| student depthwise k15, forward + backward, per layer (4) | 1.74 ms | 0.78 ms | max diff 0.017 |

The frontend's forward and input gradient are already reasonable on MIOpen (1.0 to 1.6 ms
a layer) and stay as they are.

Caveat found in review: the existing `_depthwise_shift_sum` multiplies the bf16 activations
by the fp32 weight, so under autocast it computes and returns **fp32**, not bf16 as the
Conv1d does (checked on CPU). Its activations and the tensors saved for backward are then
twice as large. The depthwise figures above must be measured again with the dtype chosen in
section 3.

Expected saving, kernel time: 9.2 ms (frontend weight gradients) + 4.5 ms (teacher
depthwise) + 3.8 ms (student depthwise) = about 17 ms. Wall time will gain less:
- The parts' GPU spans add up to the 69.5 ms step, but the profiler counts 54 ms of kernels,
  so about 14 ms of the step is the GPU waiting between kernels.
- The CPU's own work, without its wait in the KL part, is about 52 ms a step. Near that the
  step becomes CPU-bound, so 52 to 56 ms (18 to 19 it/s) is a ceiling, not an expectation.
The step is measured after each change, and the ideas ruled out below (made when the step
was GPU-bound) are measured again once it is not.

## 2. Tried and ruled out

| Change | it/s (base 14.3) | Why it does not help |
|---|---|---|
| HIP graphs (`reduce-overhead`) | 10.7 | slower on ROCm; launches are not the limit |
| No per-step wait for the GPU (async CTC gate, no `.item()`) | 12.7 | slower; the waits overlap GPU work that is the limit anyway |
| Frontend forward as one GEMM over stacked slices | 14.1 | the forward was not the slow part; the weight gradient is |
| `cudnn.benchmark`, fp16, channels_last, fp32, `MIOPEN_FIND_MODE=NORMAL` | 14.4 / 14.5 / – / slower / – | MIOpen keeps the same kernels |
| More workers, larger batch | 14.0–14.4 / same clips/s | not data- or launch-bound |

## 3. The changes (in `deepcw_distill/model.py`, plus `finetune.sh`)

Both change how a gradient or an activation is computed, never what is computed. Module
structure, parameter names and shapes stay, so existing checkpoints (`models/s3/`,
`runs/`), the teacher mapping (`teacher.py`), export (`dynamo=False`, so
`torch.onnx.is_in_onnx_export()` works), `StreamingStep` (it calls `depthwise` and the
frontend convs directly) and the `.dcwt` files are unaffected. No model needs retraining.

1. **Frontend Conv2d weight gradient as one GEMM.** A `torch.autograd.Function` used by
   `Frontend.forward` in training:
   - Forward and input gradient call the same convolution as now (`F.conv2d`,
     `torch.nn.grad.conv2d_input`): the forward output is bit-identical, so BatchNorm's
     statistics are unchanged.
   - Weight gradient: the 9 strided slices of the input after the layer's padding (causal:
     `F.pad(1, 1, 2, 0)` then `padding=0`; otherwise `padding=1` inside the conv; strides
     (2, 2) and (1, 2)) stacked to `[C·9, B·H'·W']`, times the output gradient
     `[O, B·H'·W']` in one `mm`, so the sum over batch and positions is accumulated in fp32
     inside one kernel (a `bmm` then a sum over the batch would round each clip's part).
   - Autocast: `torch.amp.custom_fwd(device_type="cuda")` / `custom_bwd`, so backward runs
     in the forward's dtypes (autocast is off in backward, and a bf16 gradient with the fp32
     weight would not mix); the weight gradient is returned in the weight's dtype.
   - `ctx.needs_input_grad` honoured: the first layer's input (the features) needs no
     gradient, so its input gradient is not computed.
   - Tested compiled: `torch.compile` with autocast and backward, at each training clip
     length (4, 8, 12 s), and with `reduce-overhead` for a CUDA user who turns it on.
2. **Depthwise conv as a compiled shift-sum, teacher included.**
   - The dtype is chosen on purpose: the weight cast to the activations' dtype
     (`w.to(y.dtype)`), so it computes in bf16 as the Conv1d does under autocast; the
     benchmark is repeated with exactly that function.
   - The gate is `torch.compiler.is_compiling() and y.is_cuda` (and the switch below), not
     `self.training`: the shift-sum only pays when Inductor fuses its 15-17 taps, and the
     evaluations run the teacher and the EMA student eager (`train.py`: "evals feed the
     teacher other lengths: it stays eager there"), where the unfused loop would be slower.
     The same gate keeps it out of export, CPU and `StreamingStep`.
   - Its known problem: on ROCm under `torch.compile` it gave NaN or huge gradients for
     st96 on about 1 step in 5 (an older torch; not st96la; not eager). That a forward-only
     use (the teacher) is safe is reasoning, not evidence: the compiled-teacher check below
     covers it. If the student's NaN recurs, the shift-sum gets an explicit backward in an
     `autograd.Function` (input gradient = shift-sum with the taps reversed; weight gradient
     = for each tap, output gradient × shifted input summed in fp32), so Inductor no longer
     derives the backward.
3. **One switch.** `DEEPCW_FAST_CONV` = `auto` (default), `1` or `0`, read once at import
   (documented as such), replacing `DEEPCW_DW_SHIFT`. `auto` means on when
   `torch.version.hip` is set **and** the tensor is on the GPU: the ROCm build sets
   `torch.version.hip` even for `--device cpu` smoke runs. On CUDA, cuDNN has fast kernels
   for these convs, so it stays off there until measured on the RTX 4060 (`--time-parts`).
4. **ROCm flags.** Only `models/s3/finetune.sh` changes: on ROCm it leaves out
   `--compile-mode reduce-overhead` (10.7 against 14.3 it/s), chosen from `torch.version.hip`.
   `models/s3/*/cmd.sh` record how those models were trained and stay as they are. The
   worker count depends on the CPU's threads, not the GPU (finetune.sh's 14 suits a
   16-thread CPU).
5. **`--compile` on ROCm.** `training.md` section 9 says `--compile` gave non-finite losses
   for `st120la` on ROCm, yet `finetune.sh` compiles st120la with 2 past chunks. Whether that
   still holds on torch 2.9.1 is checked (check 5) and the note updated either way.

## 4. Checks, each short

1. **Op level** (seconds): for the teacher, st96x4, st120la and st96la_c, forward outputs
   equal (frontend bit-identical; depthwise within bf16 rounding) and every parameter's
   gradient compared with an fp32 Conv reference: the new path's relative error no larger
   than the current path's. Run compiled with bf16 autocast, as training runs.
2. **The whole step, compiled**: one fixed batch, the S3 flags (`--teacher-amp --compile
   --compile-teacher`), the student's gradient of every parameter and the loss, old path
   against new.
3. **The compiled teacher**: `scripts/verify_teacher.py` today runs eager and fp32 only
   (and `train.py`'s help names a `--compile` option it does not have). It gets `--compile`
   and `--amp bf16`, and compares the shift-sum teacher with the Conv1d teacher at every
   training length. `check_streaming.py` (CPU, Conv1d) does not touch the new code and is
   run only as a contract check; exporting `models/s3/s3d96/best.pt` gives the same ONNX
   bytes as before.
4. **Speed**: `--time-parts 200` with the 14.3 it/s flags, before and after each of
   changes 1 and 2; section 1's table filled in again, and the ruled-out ideas measured
   again if the step has become CPU-bound.
5. **Training equivalence and the NaN**: 2,000 steps of the S3 recipe from
   `models/s3/s3d96/best.pt`: two runs of the old path (different seeds) define the
   run-to-run spread; the new path's losses at steps 500, 1000 and 2000 must fall inside it,
   and so must the deciding numbers at step 2000, strong-signal CER (the `--select strong`
   sets) and the pileup scores. Then, with `--compile`, no non-finite step in 5,000 steps of
   `st96` from scratch (the case that gave NaN) and in 5,000 steps of `st120la
   --left-chunks 2` with the S3 flags and `--durations 8,12,12`.
6. **Docs**: results and the switch in `training.md` section 9 (en, ja), `docs/ja/notes.md`
   (which documents `DEEPCW_DW_SHIFT=1`) and the shift-sum's docstring in `model.py`; this
   plan is then marked done.
