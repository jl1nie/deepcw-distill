# Plan: one decoder design in two sizes (host and CoreS3)

Status: planned 2026-12-17, revised twice the same day after independent reviews; not
started. It replaces the host-only plan of the same day. [rocm_speed_plan.md](rocm_speed_plan.md)
comes first, because it shortens the training runs here.

## 1. The problem

**Two separately grown models.** The desktop skimmer (`apps/distillcw`) and the CoreS3
(`embedded/cores3`) were trained on different recipes, judged on different evaluations, and
run behind front ends with different premises. Each fix is made for one of them, and they
drift apart. From now on they are one design: the CoreS3 model is the light member of the
family, trained and judged the same way; only its size and the device's limits differ.

**The skimmer's models can break in a long QSO.** `st120la` (4 layers, 10 past chunks) and
`st96la_c` (6 layers, 10 past chunks) let an output depend on 21.7 s and 32.2 s of past
audio (measured, section 3). Training clips are at most 12 s and start from a zero state,
so past 12 s of live audio these models run in states the loss never constrained:
- After a few seconds of noise alone they stop decoding, even strong signals. The 4 s idle
  reset (replaying 2 chunks) restarts them; what was sent before the reset is lost.
- The fixed-station model `st128la` (6 layers, 10 past chunks) dropped whole words in the
  middle of transmissions (`docs/ja/wifi_eval.md`, 2026-12-16).
- A ragchew over of several minutes with pauses to think is exactly the case at risk.

**The CoreS3's model has the right shape but narrow premises.** `st96x4` has 4 layers and 2
past chunks (6.3 s); that shape needed no idle reset when measured at width 120 (`s3_L2`;
`st96x4` itself was only scored with the reset off). But it was trained with 90% of ordinary
clips and all pileup clips seen through a 40-70 Hz channel, on scenes that are 60% "callers
after our CQ, the strongest is wanted" (`--scene-mix s3`, premises that were guessed), and
every score of it was taken with the front end using the radio's transmit state
(`txrx.txt`). Its robustness outside those premises is unmeasured.

## 2. What the measurements say, and how strongly

From the S3 work (`docs/ja/wifi_eval.md`, 2026-12-16; st120la fine-tuned 50k steps on clips of
8 and 12 s from `runs/st120la_s3`, which had **6** past chunks; the QSO corpus of 100 scenes
as built then, now `data/wifi_qso_v1`):

| Comparison | CER | Reading |
|---|---|---|
| 10 past chunks → 2 | 21.0 → 21.2% (+0.3, −0.6 to +1.2) | the long reach of attention bought nothing here |
| 2 past chunks → the same span per layer as a causal conv (`st120c`) | 21.2 → 22.6% (+1.3, +0.4 to +2.4) | local attention paid |
| reset off, 10 past chunks | +2.9 (+1.9 to +3.7) | it depends on the reset |
| reset off, 2 past chunks | +0.2 (0.0 to +0.5) | it does not |

Sweep CER with the reset / without it: 10 past chunks 3.1 / 18.0%, 3 past chunks 4.4 / 7.9%,
2 past chunks 4.0 / 4.1%. And from `docs/ja/notes.md`: `st96la_l`, `st96la_c` fine-tuned 4,000
steps with 30% of batches of 36 s clips with noise gaps (`--long-frac`, CTC only), went from
24 to 72 QSO/h in the app's demo with the reset off (114 with it), with synthetic CER
unchanged: long clips helped, without the teacher and in few steps, but did not reach the reset.

How far this carries:
- Each number is one training run; `best.pt` was chosen at different steps (s3L2: step 14k
  of 50k); the sweep has one scene per condition and no interval; 3 past chunks was never
  scored on the QSO corpus.
- "Below 18 WPM +2.8, strong fading +2.2" for 2 past chunks are two subgroups out of about
  30 comparisons, of which 1-2 can be off by chance (`wifi_eval.md` says so), and in
  `rigsim` slow transmissions are mostly hand keying.
- The explanation offered, that the steady state (the whole reach inside the audio, no clip
  start in it) is trained only on the part of each clip later than the reach, is plausible
  and `st96la_l` leans its way. It is not isolated: going from 2 to 3 past chunks changed
  the reach per layer and the steady-state share together. Step 4 tests it alone.
- Width: on the S3 corpora width 96 and width 120 (both 2 past chunks) scored the same, so
  "more width helps" is not shown either.

## 3. The reach of a model, measured

The formula in `training.md` section 3 and `embedded/tiny/src/blob.rs` (`stacked_context_s`),
layers × ((left_chunks + 1) · chunk + conv_kernel − 1) frames, overcounts: the depthwise
kernel (15) is shorter than a chunk (16), so it adds at most one chunk's worth a layer and
largely overlaps the attention's own reach. Measured from input gradients (the farthest past
input frame with a non-zero gradient, the worst place within a chunk; random weights, CPU;
reproduced by a reviewer):

| Model | Formula | Measured past reach |
|---|---|---|
| 4 layers, 2 past chunks (`st96x4`, S3 L2) | 7.4 s | 6.3 s |
| 4 layers, 3 past chunks | 9.4 s | 8.2 s |
| 4 layers, 4 past chunks | 11.3 s | 10.1 s |
| 3 layers, 3 past chunks | 7.0 s | 6.3 s |
| 4 layers, 10 past chunks (`st120la`) | 22.8 s | 21.7 s |
| 6 layers, 10 past chunks (`st96la_c`) | 34.2 s | 32.2 s |
| `st120c` (conv mixer, the same span per layer as 2 past chunks) | | 7.5 s |

Look-ahead adds exactly one chunk (0.48 s) ahead, nothing behind. The measured reach is what
counts; `training.md` and `blob.rs` are corrected in step 6.

## 4. Requirements, for both sizes

1. **Reach well inside the training clips.** How far inside is measured (step 4), not
   assumed. The decoder must read continuously with the 4 s idle reset off.
2. **Chunk attention with a short reach.** Chunk 16 (0.48 s), RoPE, one chunk of look-ahead on
   the top layer, prosign tokens: the streaming contract, latency and `distillcw-tiny`'s
   operations stay as now, so one family runs in the app (ONNX) and on the CoreS3 (`.dcwt`).
3. **One recipe.** One data mix and one schedule for both sizes; the sizes differ only in
   width (and layers, if the reach allows). Data shares (wide views, channel widths, scene
   kinds) are set from the receive-environment grid (section 5), not from one device's
   operating point. A short per-device fine-tune (the CoreS3's scenes and 50 Hz channel) is
   allowed only if step 5 shows the shared recipe loses on the device's corpora.
4. **The sizes.**
   - Host: CPU is not a constraint (a channel takes about 1.6 ms of CPU a second of audio
     now, `app.md`); latency and accuracy are.
   - CoreS3: **the shape is fixed** at `st96x4`'s (width 96, 4 layers, 2 past chunks, int8
     weights and K/V). There is no compute to spare: steady reception needed about 1.0 s of
     work per second of audio before the model shrank, and with `st96x4` core 0 is only
     29-44% idle (a model step 251 ms per 0.48 s chunk). Only its training changes.
   - Whether the CoreS3 model learns from the teacher (DeepCW) as now or from the host model
     is an option to test (S2), not a premise.
5. **Low speed and fading** must not get worse than now in either size: that is where a short
   reach may cost.
6. **Restarts only where the input breaks.** The decoder state is restarted only when the
   channel moves to another station or the receiver is muted, and each is kept only if
   measured to help.
7. **Audio-only by default, as the goal.** The decoder and front end should not need the
   radio's transmit state (CI-V) or the knowledge that we called CQ; those belong to a keyer
   function, if one is built, and are designed with it. This is not yet implementable as a
   switch: on the CoreS3 the transmit state (`front.rs` `set_tx`) drives much more than the
   noise estimate's hold: it drops the lock and the candidates, ignores the audio from before
   (`rx_from`), restarts with a lead (`after_tx`, `fresh`, `quiet_lead`), gives core 0 its
   catch-up time while we transmit (`tx_tail_s`, resting), reads the side callers at the start
   of our transmission, and drives partner hold and `strong_cq`. The app's demo resets its
   decoders when our transmission ends (`core/src/demo.rs`). The way there:
   - Step 0 records what the IC-705's network audio carries while we transmit: silence, or
     sidetone/QSK audio (with sidetone the decoder would copy our own CW), and how the
     receiver's AGC recovers after; that recording sets `rigsim`'s mute model, which today is
     exact zeros with 5 ms ramps and no AGC recovery.
   - If it is silence, the transmit state can be detected from the audio (a stretch far below
     the noise floor, told apart from lost packets, which the client also fills with zeros).
     Detection needs some length of silence, so every duty driven by it starts that much
     later (side calls, `rx_from`). Each `set_tx` duty is then kept, replaced or dropped by
     measurement, on the host corpora **and** on the CoreS3 (real-time budget and side calls
     cannot be judged on the host).

## 5. The receive environment assumed

| Part | Assumed | Not assumed |
|---|---|---|
| Radio filter | CW filter of 300, 500 or 1000 Hz, centred near the pitch | NR, NB, APF, PBT shifts, SSB filters |
| Radio AGC | ordinary AGC (fast to slow) or off | |
| Radio audio | the receiver's audio; while we transmit, to be recorded (step 0) | CW messages sent |
| Decoder view | the model's 400-1200 Hz at 3200 Hz (the teacher's contract); a channel of 50 Hz on the CoreS3, 25/50/100 Hz in the app | |

Robustness is asked across this, not only at the operating point. What the grid can and
cannot decide:
- **SNR is fixed per station** (in 2500 Hz, as `rigsim` defines it). A wider channel lets in
  more noise, so "the same across widths" is asked for strong signals (+10 dB and over); at
  lower SNR the CER is reported.
- **The noise estimate is part of the model's input**, not a front-end knob: the per-clip
  0.9 quantile (400 frames × 65 bins live) is what training feeds the teacher and the student
  (`x_ref`), so changing it means retraining. In a 50 Hz channel the passband is about 4 of
  the 65 bins, so the quantile already sits on the filter's skirt; with 200 Hz or the whole
  view and a keyed station it follows the signal.
- **Cells outside training are diagnostic.** Training's channels are 40-100 Hz (S3: 40-70),
  so the 200 Hz and whole-view cells are outside it and the baselines may fail there by
  construction. The grid's job is to set the recipe's data shares (requirement 3); it passes
  or fails models only in the cells the recipe trains.

## 6. The steps

Each step says what decides the next. Rough costs assume the ROCm plan's speed.

0. **On the IC-705** (needs the radio, about an hour): record its network audio while we
   transmit and as we return to receive.
1. **Tools** (days of work; most do not exist yet):
   - A continuous evaluator for the app's front end (the skimmer's channels, through the
     Python reference engine or `distillcw-cli`), alongside `decode_stream` (the CoreS3's
     single-station front end). Pass/fail runs decode **whole streams**; speed comes from
     running corpora and models in parallel, not from splitting streams.
     `scripts/decode_parallel.py` (one cold process per scene, justified by the restart at
     our transmission) is for screening only.
   - Corpus options: a 300 Hz radio filter (`rigsim` has 500 and 1000); decoder channels of
     25, 200 Hz and the whole view; stretches before a transmission of noise (2-120 s), mute,
     another station or a carrier; disturbances mid-transmission; whole W1AW recordings;
     speeds 8-12 and 35-45 WPM; prosigns; the mute model from step 0.
   - Scoring: characters attributed to stations (for "near" interference), the delay from
     keying to character, recovery time, confidence (the picker and the 0.6 side-call
     threshold depend on it); speed bands as `compare_models.py` splits them, plus under 12.
   - In `train.py`: the continuous-stream evaluation (section 7); for S2, a loader for a
     streaming student as teacher (`teacher.load_teacher` reads only DeepCW's ONNX), its own
     `--kd-delay`, and its 46-class prosign output folded for `prosign.fold_kd` (which
     assumes a 42-class teacher); for lever B, see step 4.
2. **Baselines** (host CPU, hours): the app's `st120la` and `st96la_c`, and the CoreS3's
   `st96x4`, on the primary metrics and viewpoints of section 7; `st96x4` also without the
   transmit state; a pilot of each corpus to size it (section 7).
3. **ROCm speed** ([rocm_speed_plan.md](rocm_speed_plan.md)), then the training speed of each
   candidate width measured (14.3 it/s is st96x4's; wider is slower).
4. **Reach against clip length, isolated** (GPU; about 12 fine-tunes of 20-50k steps): one
   shape (width 120, 4 layers) at 2 and at 4 past chunks (6.3 and 10.1 s), each trained
   on `--durations 8,12,12`, on 12 s only, and with long clips added cheaply as `st96la_l`
   was (`--long-frac 0.3 --long-dur 24`, CTC only), two seeds each; reset off; scored on
   viewpoints 1, 6 and 7. Decides: the reach allowed for the clips used, and whether lever B
   is worth building (if long clips let 4 past chunks pass viewpoint 1 and win at low speed,
   but CTC-only long clips again cost strong signals).

   **Lever B** (built only after that decision): KL targets for 24 s clips from the teacher run
   over 12 s windows every 6 s, keeping the centre frames, as `w1aw.teacher_logprobs` does
   (about 3× the teacher's cost a clip), not DeepCW's `PosteriorStitcher` (about 7 s windows
   every second, about 20×, and its averaged log-probs are not normalised). Code it needs:
   the teacher's windows are each normalised on their own while the student sees the whole
   clip's normalisation (match them, e.g. the student's normalisation per 12 s window too);
   `--ctc-gate` scores the teacher per clip; `pileup.make_scene` places starts within
   `min(3, 0.25·dur)` and was built for clips up to 12 s; pileup clips stitch `teacher_audio`
   (the wanted station alone).
5. **Candidates**, one recipe (requirement 3), built from the st96la_c and S3 recipes:
   `--durations` as step 4 decided, `--mid-start 0.3`, the noise-reference jitter, look-ahead
   and prosign tokens, data shares from step 2's grid. Each from scratch is about 150-200k
   steps; at the measured speeds, hours to most of a day per candidate.

   | Name | Size | Shape | Start | Why |
   |---|---|---|---|---|
   | H0 | host | `st120la` with the reach step 4 allows | fine-tuned from the app's `st120la` | the cheapest; the route already proven on the S3 |
   | H1 | host | width 160, 4 layers, same reach | from scratch | whether width helps the host |
   | S0 | CoreS3 | `st96x4` as it is | (now) | the baseline |
   | S1 | CoreS3 | `st96x4` | from scratch, the one recipe | the family member |
   | S2 | CoreS3 | `st96x4` | the host winner as teacher | the option of requirement 4 |

   **Decision points.**
   - No host candidate passes viewpoint 1 with the reset off: keep `st120la` with its reset in
     the app, and build lever B if step 4 pointed to it.
   - S1 and S2 both lose to S0 on the CoreS3's primary metrics: keep S0, and try the shared
     recipe plus a short per-device fine-tune (requirement 3).
   - A host candidate wins but not at low speed: report it and decide with the user whether
     the low-speed loss is acceptable.
6. **Adoption**: the host winner replaces `apps/distillcw/models/model_stream.onnx`
   (`training.md` section 8); the CoreS3 winner its `.dcwt`. The reset rule
   (`Blob::idle_reset_s`, `deepcw_gui/engine.py`, `core/src/engine.rs`, golden data
   regenerated) follows the measured reach and the clip length of step 4, not a fixed 12 s;
   `blob.rs`'s reach and `training.md` section 3 are corrected to the measured values.

## 7. Evaluation

**How models are judged.** A per-clip evaluation, where every clip starts a fresh decoder on
noise as in training, once said 12.5% where the same pileup audio decoded as one stream said
30.3% (93% without the reset; `docs/ja/wifi_eval.md`, 2026-12-14). So:
- Pass or fail is decided only by decoding as the device does: whole continuous streams, the
  real front end, the idle reset off, audio from `rigsim` (written apart from the training
  generators, though it shares `synth`'s call and word lists and Morse table and `pileup`'s
  exchanges) or recorded. Per-clip evaluations (`log.jsonl`, `eval_pileup.py`,
  `eval_hallucination.py`) stay as regression guards.
- `best.pt` is chosen by per-clip sets today. `train.py` gets a continuous-stream evaluation:
  a few minutes of clips joined into one stream, run through the model's full-sequence
  forward with the chunk mask (equal to streaming, `check_streaming.py`) and the live noise
  normalisation (the past 6 s), without a front end. The choice of checkpoint stays strong-
  signal CER first (`--select strong`), the stream CER breaking near-ties.

**Primary metrics, fixed before any run** (both sizes; pass/fail):
1. Strong signals: 0 errors on +20 dB transmissions, prosigns and 35-45 WPM inside long streams.
2. QSO corpus CER, paired against the current model: the upper end of the 95% interval
   (resampling whole scenes, `compare_models.py`) below +1.0 point.
3. What came before (viewpoint 1): CER after 120 s of noise against after 2 s, reset off,
   paired interval within ±1.0 point; no transmission lost whole.
4. CQ corpus calls copied (CoreS3) / QSO/h in the app's demo (host): not worse, as in 2.

Everything else is secondary: reported with its interval; a secondary result counts against a
model only if its interval excludes the margin and it repeats on a second seed or corpus.
Corpus sizes come from a pilot in step 2: the interval's half-width depends on how alike the
two models are (±0.9 and ±0.25 have both been seen on 100 scenes), so each corpus is sized for
about ±0.5 on the comparisons it serves.

**Viewpoints**, on continuous streams, both sizes; int8 and float compared once per model:

| # | Viewpoint | Measured how | Bar |
|---|---|---|---|
| 1 | What came before | the same transmissions after 2, 4, 8, 16, 30 and 120 s of noise, after a mute, after another station, after a carrier | primary metric 3 (the 120 s case); the others reported |
| 2 | Small shifts | start offsets of 0-480 ms, pitch 400-900 Hz, level ±10 dB / AGC gain | CER within ±1.0; no transmission lost whole |
| 3 | Nothing read that is not there | an hour of noise, QRN, carriers, a neighbour outside the channel | characters an hour (Poisson interval) and confident ones not above now's; no callsign-like word |
| 4 | Recovery | a QRN burst, a carrier, a deep fade, a strong neighbour pumping the AGC, mid-transmission | median and 90th percentile of the seconds until characters are right again, not over now's +0.5 s |
| 5 | Delay | keying to character, from the stream's timing | median and 90th percentile not over now's +0.2 s |
| 6 | Strong signals | as primary metric 1 | 0 errors |
| 7 | Speed | under 12, 12-18, 18-25, 25 WPM and over (`compare_models.py`'s bands plus the lowest); keyer / bug / hand | each band not worse (interval as metric 2) |
| 8 | Operating result | calls copied and wrong calls (CQ and QSO corpora); QSO/h and busted QSOs in the app's demo; side calls on the CoreS3 | primary metric 4; busted 0 |
| 9 | Confidence | wrong characters among those over the picker's and the side calls' thresholds | not above now's |
| 10 | Mid-transmission start | a channel opened 1-5 s into a transmission (the 3 s catch-up), reset off | the rest of the transmission read (CER as metric 2) |
| 11 | Real signals | real QSOs recorded from the IC-705's network audio, transcribed by hand | catches gross failures and checks the simulator on large differences; 30 minutes cannot rank models about 1 point apart |
| 12 | The device | the CoreS3 on the fake IC-705 (`fake_radio`), the 100-minute CQ corpus | lag bounded; the same text as the host while the lag is under `hurry_s` (1.5 s; beyond it the device hurries and at 4 s sheds text by design) |

On the CoreS3 only viewpoint 12 and spot checks run (the corpora are hours of real time);
everything else runs on the host through `decode_stream`, which is the same code.

**The receive-environment grid** (secondary; it sets data shares, section 5): one station at a
fixed SNR; radio filter 300 / 500 / 1000 Hz × decoder channel 25 / 50 / 100 Hz (trained) and
200 Hz / the whole view (diagnostic) × interference none / far (150 Hz and more, up to
+10 dB) / near (within 50 Hz, −10 to +6 dB against the wanted station). In the trained cells:
with none, strong signals 0 errors; with far, read at the channels that exclude it; with near,
no character of the other station copied as the wanted one's (scored by attribution).

The usual numbers stay as context: strong-signal sets, W1AW, CPU per channel (host) and per
chunk (CoreS3).
