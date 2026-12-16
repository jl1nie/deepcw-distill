# Plan: faster training on ROCm (RX 7900 XTX)

Status: planned 2026-12-17, revised twice the same day after independent reviews; not implemented. The measurements below are what the plan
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
- The step is mostly bound by GPU work: batch 128 gives the same clips per second as 64
  (about 880 against 915), and in `--time-parts 200` the parts' GPU spans cover the step
  (with gaps between kernels inside them, below):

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

Expected saving: the benchmarks say 9.2 ms (frontend weight gradients) + 4.5 ms (teacher
depthwise) + 3.8 ms (student depthwise) = about 17 ms, but that overstates it:
- They ran 12 s clips; the S3 recipe's `--durations 8,12,12` average 10.7 s.
- The frontend's 11.1 ms of weight gradients plus the student's depthwise backward and the
  input gradients add up to more than the profile's 14.8 ms of `convolution_backward` a step
  (1,105 kernels a step): the convs run faster inside the step than alone.
- The parts' GPU spans cover the 69.5 ms step, but the profiler counts 54 ms of kernels, so
  about 14 ms is the GPU waiting between kernels.
- The CPU's own work, without its wait in the KL part, is about 52 ms a step (and the
  backward and features parts may hold waits too). The step reaches that floor almost at
  once.
So 52 to 56 ms (18 to 19 it/s) is the likely result, bounded by the CPU, and less if the
kernel saving is smaller. The step is measured after each change, and the ideas ruled out
below (made when the step was GPU-bound) are measured again once it is CPU-bound.

## 2. Tried and ruled out

| Change | it/s (base 14.3) | Why it does not help |
|---|---|---|
| HIP graphs (`reduce-overhead`) | 10.7 | slower on ROCm; launches are not the limit |
| No per-step wait for the GPU (async CTC gate, no `.item()`) | 12.7 | slower; the waits overlap GPU work that is the limit anyway |
| Frontend forward as one GEMM over stacked slices | 14.1 | the forward was not the slow part; the weight gradient is |
| `cudnn.benchmark`, fp16, channels_last, fp32, `MIOPEN_FIND_MODE=NORMAL` | 14.4 / 14.5 / – / slower / – | MIOpen keeps the same kernels |
| More workers, larger batch | 14.0–14.4 / same clips/s | not data- or launch-bound |

## 3. The changes (`deepcw_distill/model.py`, `models/s3/finetune.sh`, `scripts/verify_teacher.py`, `train.py`'s help)

Both change how a gradient or an activation is computed, never what is computed. Module
structure, parameter names and shapes stay, so existing checkpoints (`models/s3/`,
`runs/`), the teacher mapping (`teacher.py`), `StreamingStep` (it calls `depthwise` and the
frontend convs directly) and the `.dcwt` files are unaffected. Export uses `dynamo=False`
with the model in eval mode: that is what keeps both changes out of the ONNX, since under a
dynamo export `torch.compiler.is_compiling()` would be true. No model needs retraining.

**The gate, for both changes**: the switch below is on, `torch.compiler.is_compiling()`
(evaluated while dynamo traces, so it holds in the compiled forward and backward, and with
`reduce-overhead`), and the input is on the GPU. Eager runs (the default without
`--compile`, the evaluations, the teacher in evals, BN recalibration) keep today's code.

1. **Frontend Conv2d weight gradient as a GEMM.** A `torch.autograd.Function` in
   `Frontend.forward` under the gate:
   - Forward: the input and the weight are cast explicitly to the autocast dtype
     (`torch.get_autocast_dtype("cuda")` when autocast is on, else left as they are), the
     convolution is `F.conv2d` on those, and **the cast tensors** are saved for backward.
     The output equals today's to the bit (autocast casts the same way), so BatchNorm's
     statistics are unchanged. (`custom_fwd`/`custom_bwd` do not help: what is saved is the
     uncast fp32 weight, and `conv2d_input` with a bf16 gradient and an fp32 weight fails
     on the GPU, checked.)
   - Input gradient, only when `ctx.needs_input_grad[0]` (not for the first layer, whose
     input is the features): `torch.nn.grad.conv2d_input` with the saved bf16 weight.
   - Weight gradient: the 9 strided slices of the saved input after the layer's padding
     (causal: `F.pad(1, 1, 2, 0)` then `padding=0`; otherwise `padding=1` inside the conv;
     strides (2, 2) and (1, 2)) times the output gradient, as either one `mm`
     (`[O, B·H'·W'] × [B·H'·W', C·9]`, accumulated in fp32 inside the GEMM, written once in
     bf16) or a `bmm` per clip summed in fp32, whichever the benchmark of the real shapes
     (K = B·H'·W' is about 845k for the first layer at 12 s, a skinny GEMM that may be slow
     without split-K) shows faster at no worse error; returned in the weight's dtype (fp32).
2. **Depthwise conv as a compiled shift-sum, teacher included**, under the gate and only for
   kernels of at most 17 taps (`st120c`'s conv mixer, 48 to 64 taps, keeps the Conv1d).
   - Weight **and bias** cast to the activations' dtype, so it computes and returns bf16
     like the Conv1d under autocast (the bias is the teacher's folded BatchNorm; added in
     fp32 it promoted the result back to fp32, checked). The output dtype is asserted in
     check 1, and the speed measured again with exactly this function.
   - Its known problem: on ROCm under `torch.compile` the old shift-sum (which ran in fp32)
     gave NaN or huge gradients for st96 on about 1 step in 5 (an older torch; not st96la;
     not eager). The bf16 version gets a different Inductor graph, so that evidence carries
     over in neither direction, and the teacher's forward-only use is checked, not assumed
     safe. If NaN recurs, the shift-sum gets an explicit backward in an `autograd.Function`
     (input gradient = shift-sum with the taps reversed; weight gradient = for each tap,
     output gradient × shifted input summed in fp32).
3. **One switch.** `DEEPCW_FAST_CONV` = `auto` (default), `1` or `0`, read once at import
   (documented so), replacing `DEEPCW_DW_SHIFT`. `auto` is on when `torch.version.hip` is set
   (the gate's GPU test keeps CPU runs on the ROCm build out). On CUDA it stays off until
   measured on the RTX 4060 (`--time-parts`). Old-against-new comparisons run each path in
   its own process (`DEEPCW_FAST_CONV=0` and `=1`), never by flipping the switch in one.
4. **ROCm flags.** Only `models/s3/finetune.sh` changes: on ROCm it leaves out
   `--compile-mode reduce-overhead` (10.7 against 14.3 it/s), chosen from `torch.version.hip`.
   `models/s3/*/cmd.sh` record how those models were trained and stay as they are. The
   worker count depends on the CPU's threads (finetune.sh's 14 suits a 16-thread CPU).
5. **`--compile` on ROCm.** `training.md` section 9 says it gave non-finite losses for
   `st120la`, yet `runs/s3_L2` (`models/s3/s3L2/cmd.sh`) was trained compiled on ROCm and
   `finetune.sh` compiles it. Check 5 settles it on torch 2.9.1; the note is updated either way.

## 4. Checks, each with its bar

Each path runs in its own process (change 3). Models: the teacher, `st96x4`, `st120la`,
`st96la` (the preset of the app's `st96la_c`) and `st120c` (which must keep its Conv1d).

1. **Op level** (seconds, compiled, bf16 autocast, clips of 4, 8, 12 and 36 s, the last for
   `--long-frac`): output dtypes equal to today's path; forward outputs equal (frontend
   bit-identical, depthwise within bf16 rounding); every parameter's gradient against an
   fp32 eager reference: the new path's relative error at most today's path's error ×1.2.
2. **The whole step** (compiled, S3 flags, one fixed batch): dropout off and BatchNorm
   buffers restored between the two paths (dropout's random stream and BN's running stats
   would otherwise differ); loss and every parameter's gradient compared with an fp32 eager
   reference: the new path's error at most today's ×1.2.
3. **The compiled teacher**: `scripts/verify_teacher.py` gets `--compile` and `--amp bf16`
   (it is eager and fp32 today, comparing with ONNX on 11 s clips; `train.py`'s help already
   names a `--compile` it does not have) and lengths 4, 8, 12 s. Bar: against the fp32 teacher,
   the shift-sum bf16 teacher's argmax agreement and mean KL are no worse than the Conv1d bf16
   teacher's. `check_streaming.py` (CPU, Conv1d) does not touch the new code and is run only
   as a contract check; exporting `models/s3/s3d96/best.pt` gives the same ONNX bytes as before.
4. **Speed**: `--time-parts 200` with the 14.3 it/s flags before and after each change;
   section 1's table filled in again, and the ruled-out ideas measured again.
5. **Training equivalence and the NaN**: 2,000 steps of the S3 recipe from
   `models/s3/s3d96/best.pt`, new against old **with the same seed** (the data is then the
   same, so their difference is the run-to-run nondeterminism of a compiled ROCm run), and
   again with a second seed. Bar: losses averaged over windows of 100 steps differ by no
   more than two old-path runs of the same seed differ; strong-signal CER (the `--select
   strong` sets) stays 0 and the pileup scores at step 2000 within that spread. Then 5,000
   steps each of `st96` from scratch and of `st120la --left-chunks 2` with the S3 flags and
   `--durations 8,12,12`, compiled: the `nonfinite` count in the log is 0 (with
   `--fused-adam` a bad step is skipped silently, so the log's count is what to read).
6. **Docs**: results and the switch in `training.md` section 9 (en, ja), `docs/ja/notes.md`
   (which documents `DEEPCW_DW_SHIFT=1`) and the shift-sum's docstring in `model.py`; this
   plan is then marked done.
