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
   is measured, not assumed (section 5).
2. **Keep chunk attention, short reach.** Chunk 16 (0.48 s), RoPE, one chunk of look-ahead on
   the top layer, prosign tokens: the app's streaming contract and latency stay as now.
3. **Spend the host's CPU on width**, which does not lengthen the context; layers and reach
   per layer trade against each other.
4. **Low speed** (below 18 WPM) must not get worse than `st120la` now: this is where a short
   reach costs.
5. The skimmer's existing bar (`training.md`, section 7): strong-signal sets 0, W1AW, pileup
   scenes, and QSO/h in the app's demo not lower.
6. **No reliance on the idle reset.** A model must read continuously with the 4 s idle reset
   off. The decoder is restarted only where its input really breaks: the channel moves to
   another station, or the receiver is muted. Each of those is kept only if measured to help.
7. **Audio in, nothing else, by default.** The decoder does not use the radio's transmit state
   (CI-V) or the knowledge that we called CQ. Those belong to a keyer function, if one is
   built, and are designed with it. The receiver's mute while we transmit (digital silence,
   no noise) is handled from the audio alone: frames far below the noise floor do not enter
   the noise estimate (what CI-V's transmit state does now through `hold_noise`).

## 3a. The receive environment assumed

| Part | Assumed | Not assumed |
|---|---|---|
| Radio filter | CW filter of 300, 500 or 1000 Hz, centred near the pitch | NR, NB, APF, PBT shifts, SSB filters |
| Radio AGC | ordinary AGC (fast to slow) or off | |
| Radio audio | the receiver's audio only; muted (silent) while we transmit | transmit state, CW messages sent |
| Decoder view | the model's 400-1200 Hz at 3200 Hz (the teacher's contract); a channel of 50 Hz on the CoreS3, 25/50/100 Hz in the app | |

Robustness is required across this, not only at the operating point: with one station and
no interference the CER must not depend on the radio filter or the decoder's channel width,
even with both wide.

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

## 5. Evaluation

**How models are judged.** A per-clip evaluation, where every clip starts a fresh decoder on
noise as in training, once said 12.5% where the same pileup audio decoded as one stream said
30.3% (93% without the reset; `docs/ja/wifi_eval.md`, 2026-12-14). So:

- Pass or fail is decided only by evaluations that decode as the device does: one continuous
  stream, the real front end, the idle reset off, audio made by code apart from the training
  data's (`rigsim.py`) or recorded. Per-clip evaluations (`log.jsonl`, `eval_pileup.py`,
  `eval_hallucination.py`) stay as regression guards.
- `best.pt` is chosen by per-clip sets today. A continuous-stream evaluation of a few minutes
  through the streaming path is added to `train.py`'s evaluation, so the choice of checkpoint
  sees the same thing.

**What is measured**, each on continuous streams, with its bar:

| # | Viewpoint | Measured how | Bar |
|---|---|---|---|
| 1 | No change with time | the same transmissions inserted 1, 10 and 60 minutes into a stream | the same text each time |
| 2 | Stable against small shifts | start offsets of 0-480 ms, pitch 400-900 Hz, level ±10 dB / AGC gain | CER within 0.3 points; no transmission lost whole |
| 3 | Nothing read that is not there | an hour of noise, QRN, carriers, a neighbour outside the channel | characters an hour, and confident ones, no higher than now; no callsign-like word |
| 4 | Recovery | a QRN burst, a carrier, a deep fade, a strong neighbour pumping the AGC, mid-transmission | seconds until characters are right again |
| 5 | Delay | keying to character, from the stream's timing | the distribution, not longer than now |
| 6 | Strong signals | +20 dB transmissions inside long streams | 0 errors |
| 7 | Operating result | calls copied and wrong calls (CQ and QSO corpora); QSO/h and busted QSOs in the app's demo | not worse than now |
| 8 | Real signals | real QSOs recorded from the IC-705's network audio (hand keys, real filters and AGC), transcribed by hand, about 30 minutes | CER and calls; and the simulator's corpora rank models the same way |

Plus the receive-environment grid: one station; radio filter 300 / 500 / 1000 Hz × decoder
channel 50 / 100 / 200 Hz / the whole view × interference none / far (150 Hz and more) / near
(within 50 Hz). Bar: with none, CER flat across widths (strong signals 0); with far, read at
the narrow channels; with near, nothing from the other station is copied as the wanted one.

The usual numbers stay as context: strong-signal sets 0, W1AW, the QSO corpus by speed and
fading (`scripts/compare_models.py`), CPU per channel against 1.6 ms a second.

**First runs**, on the current models (`st120la`, `st96la_c`, and `st96x4`): viewpoint 1 and
whole W1AW recordings with pauses of 2, 4 and 8 s of noise cut in at word gaps, reset off.
They size the problem and are the baseline. For the CoreS3, the CQ and QSO corpora are also
scored without the transmit state (`decode_stream` without `--txrx`) against with it: if the
difference is within the interval, the CoreS3 goes audio-only by default too.

## 6. Then

The winner replaces `apps/distillcw/models/model_stream.onnx` (`training.md`, section 8). The
app's idle reset then follows the model as the CoreS3 does (`Blob::idle_reset_s`: only for a
stacked context over the limit) in `deepcw_gui/engine.py` and `core/src/engine.rs`, with the
golden data regenerated. The rule of requirement 1 goes into `training.md` section 3 and
`model.md` with the numbers found.
