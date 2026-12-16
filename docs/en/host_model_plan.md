# Plan: a host (skimmer) model that cannot break in a long QSO

Status: planned 2026-12-17, not started. It follows [rocm_speed_plan.md](rocm_speed_plan.md),
which makes the training runs here shorter.

## 1. The problem

The app's models, `st120la` (4 layers, 10 past chunks) and `st96la_c` (6 layers, 10 past
chunks), let an output depend on 22.8 s and 34.2 s of past audio (`training.md`, section 3:
layers × ((left_chunks + 1) · chunk + conv_kernel − 1) frames of 30 ms). Training clips are
at most 12 s and start from a zero state, so on live audio past 12 s these models run in
states the loss never constrained. What we have seen:

- After a few seconds of noise alone they stop decoding, even strong signals. The 4 s idle
  reset (replaying 2 chunks) restarts them; what was sent before the reset is lost.
- The fixed-station model `st128la` (6 layers, 10 past chunks, 34.2 s) dropped whole words in
  the middle of transmissions (`docs/ja/wifi_eval.md`, 2026-12-16).
- A ragchew over of several minutes with a pause of 2-4 s to think is the case the app
  cannot be trusted with: the pause can stop the model, and the reset loses the text before it.

A decoder whose output depends on how long it has been listening is not acceptable. The
fix is structural, not another reset rule.

## 2. What the measurements already say

From the S3 work (`docs/ja/wifi_eval.md`, 2026-12-16; st120la fine-tuned 50k steps on clips of
8 and 12 s; QSO corpus `data/wifi_qso`, 100 scenes, 377 transmissions):

| Comparison | CER | Reading |
|---|---|---|
| 10 past chunks → 2 (22.8 s → 7.4 s) | 21.0 → 21.2% (+0.3, −0.6 to +1.2) | the long reach of attention buys nothing |
| 2 past chunks → the same span as a causal conv (`st120c`) | 21.2 → 22.6% (+1.3, +0.4 to +2.4) | local attention does pay |
| reset off, 10 past chunks | +2.9 (+1.9 to +3.7) | it depends on the reset |
| reset off, 2 past chunks | +0.2 (0.0 to +0.5) | it does not |

On the sweep, CER with the reset / without it: 10 past chunks (22.8 s) 3.1 / 18.0%,
3 past chunks (9.4 s) 4.4 / 7.9%, 2 past chunks (7.4 s) 4.0 / 4.1%. So with 8 and 12 s clips
a stacked context of 9.4 s already leans on the reset and 7.4 s does not. The reason: the
steady state (the whole context inside the audio, no clip start in it) is trained only on the
part of each clip later than the stacked context, 4.6 s of a 12 s clip at 7.4 s, 2.6 s at 9.4 s.

The cost of 2 past chunks: below 18 WPM +2.8 points, strong fading +2.2 (within the QSO corpus).

On the host CPU is not a constraint: a channel of the current model takes about 1.6 ms of
CPU per second of audio (`app.md`), 20 ms/s for 12 channels.

## 3. Requirements

1. **Stacked context well inside the training clips.** The ratio of steady-state frames to
   clip length is what matters; the measured safe point is 7.4 s with 12 s clips. Acceptance
   is measured, not assumed (section 5, test 2).
2. **Keep chunk attention, short reach.** Chunk 16 (0.48 s), RoPE, one chunk of look-ahead on
   the top layer, prosign tokens: the app's streaming contract and latency stay as now.
3. **Spend the host's CPU on width**, which does not lengthen the context; layers and reach
   per layer trade against each other.
4. **Low speed** (below 18 WPM) must not get worse than `st120la` now: this is where a short
   reach costs.
5. The skimmer's existing bar (`training.md`, section 7): strong-signal sets 0, W1AW, pileup
   scenes, and QSO/h in the app's demo not lower.

## 4. Two levers and the candidates

**Lever A, a shorter context** (training unchanged: clips ≤ 12 s, the teacher's window).

| Candidate | Width | Layers | Past chunks | Depthwise kernel | Stacked context |
|---|---|---|---|---|---|
| A1 | 160 | 4 | 2 | 15 | 7.4 s |
| A2 | 192 | 4 | 2 | 15 | 7.4 s |
| A3 | 160 | 3 | 3 | 15 | 7.0 s (more reach a layer, for low speed) |

**Lever B, longer training clips.** The teacher reads at most 12 s, but DeepCW itself decodes
long audio by running 12 s windows every second and averaging the overlapping frames
(`third_party/deepcw-engine/examples/python/decode_morse.py`, `PosteriorStitcher`). The same
stitching gives KL targets for clips of 24-30 s at about 3× the teacher's cost a clip. Then a
longer reach becomes safe, which is what low speed wants:

| Candidate | Width | Layers | Past chunks | Stacked context | Clips |
|---|---|---|---|---|---|
| B1 | 160 | 4 | 4 | 11.3 s | 24 s, stitched teacher |

B needs new code in `train.py` (stitched teacher targets for clips over 12 s; CTC labels are
already available for long clips, `--long-frac`) and is tried only if A loses at low speed.

All candidates are new widths, so they train from scratch on the st96la_c recipe
(`training.md`, section 4), compressed: base distillation 150k steps, then the augmentation,
look-ahead/prosign and skimmer-channel stages. About 3.5 h a candidate at the current
14.3 it/s on the 7900 XTX, less after the ROCm plan.

## 5. Tests

1. **The usual bar**: strong-signal sets 0; W1AW; `scripts/eval_pileup.py`; the QSO corpus
   `data/wifi_qso` through `scripts/compare_models.py`, split by speed and fading.
2. **No dependence on the reset**: on the sweep (`data/wifi_eval`) and the QSO corpus, CER
   with the reset off within 0.3 points of CER with it.
3. **Long transmissions**: whole W1AW practice recordings (`data/w1aw/raw`, minutes of
   continuous text at 10-40 WPM, with noise added at a few SNRs) through the app's streaming
   path with the reset off; and the same with pauses of 2, 4 and 8 s of noise cut in at word
   gaps. The text after each pause must be read as well as without the pause.
4. **The app's demo**: `scripts/distillcw_demo_matrix.py` as in `training.md` 7.4.
5. **CPU**: per channel per second of audio, against the 1.6 ms now.

Test 3 is run first on the current models (`st120la`, `st96la_c`, and `st96x4` for
comparison): it sizes the problem and is the baseline.

## 6. Then

The winner replaces `apps/distillcw/models/model_stream.onnx` (`training.md`, section 8). The
app's idle reset then follows the model as the CoreS3 does (`Blob::idle_reset_s`: only for a
stacked context over the limit) in `deepcw_gui/engine.py` and `core/src/engine.rs`, with the
golden data regenerated. The rule of requirement 1 goes into `training.md` section 3 and
`model.md` with the numbers found.
