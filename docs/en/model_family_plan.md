# Plan: one decoder design in two sizes (host and CoreS3)

Status: planned 2026-12-17, revised the same day after an independent review; not started.
It replaces the host-only plan of the same day. [rocm_speed_plan.md](rocm_speed_plan.md)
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

**The CoreS3's model has the right shape but narrow premises.** `st96x4` (4 layers, 2 past
chunks, 6.3 s) needs no idle reset (measured). But it was trained with 90% of ordinary clips
and all pileup clips seen through a 40-70 Hz channel, on scenes that are 60% "callers after
our CQ, the strongest is wanted" (`--scene-mix s3`, premises that were guessed), and every
score of it was taken with the front end using the radio's transmit state (`txrx.txt`).
Its robustness outside those premises is unmeasured.

## 2. What the measurements say, and how strongly

From the S3 work (`docs/ja/wifi_eval.md`, 2026-12-16; st120la fine-tuned 50k steps on clips of
8 and 12 s from `runs/st120la_s3`, which had **6** past chunks; QSO corpus `data/wifi_qso` as
then built, 100 scenes):

| Comparison | CER | Reading |
|---|---|---|
| 10 past chunks → 2 | 21.0 → 21.2% (+0.3, −0.6 to +1.2) | the long reach of attention bought nothing here |
| 2 past chunks → the same span as a causal conv (`st120c`) | 21.2 → 22.6% (+1.3, +0.4 to +2.4) | local attention paid |
| reset off, 10 past chunks | +2.9 (+1.9 to +3.7) | it depends on the reset |
| reset off, 2 past chunks | +0.2 (0.0 to +0.5) | it does not |

Sweep CER with the reset / without it: 10 past chunks 3.1 / 18.0%, 3 past chunks 4.4 / 7.9%,
2 past chunks 4.0 / 4.1%.

How far this carries:
- Each number is one training run; `best.pt` was chosen at different steps (s3L2: step 14k
  of 50k); the sweep has one scene per condition and no interval; 3 past chunks was never
  scored on the QSO corpus.
- "Below 18 WPM +2.8, strong fading +2.2" for 2 past chunks are two subgroups out of about
  30 comparisons, of which 1-2 can be off by chance (`wifi_eval.md` says so), and in
  `rigsim` slow transmissions are mostly hand keying.
- The explanation offered, that the steady state (the whole reach inside the audio, no clip
  start in it) is trained only on the part of each clip later than the reach, is plausible.
  It is not isolated: going from 2 to 3 past chunks changed the reach per layer and the
  steady-state share together. Section 6, step 4 tests it alone.
- Width: on the S3 corpora width 96 and width 120 (both 2 past chunks) scored the same, so
  "more width helps" is not shown either.

## 3. The reach of a model, measured

The formula in `training.md` section 3 and `embedded/tiny/src/blob.rs` (`stacked_context_s`),
layers × ((left_chunks + 1) · chunk + conv_kernel − 1) frames, overcounts: the depthwise
kernel (15) is shorter than a chunk (16), so it adds at most one chunk's worth a layer and
largely overlaps the attention's own reach. Measured from input gradients (the farthest past
input frame with a non-zero gradient, the worst place within a chunk; random weights, CPU):

| Model | Formula | Measured past reach |
|---|---|---|
| 4 layers, 2 past chunks (`st96x4`, S3 L2) | 7.4 s | 6.3 s |
| 4 layers, 3 past chunks | 9.4 s | 8.2 s |
| 4 layers, 4 past chunks | 11.3 s | 10.1 s |
| 3 layers, 3 past chunks | 7.0 s | 6.3 s |
| 4 layers, 10 past chunks (`st120la`) | 22.8 s | 21.7 s |
| 6 layers, 10 past chunks (`st96la_c`) | 34.2 s | 32.2 s |

Look-ahead adds 0.7 s ahead, not behind. The measured reach is what counts; the formula in
`training.md` and `blob.rs` is corrected when this plan is carried out (section 6, step 6).

## 4. Requirements, for both sizes

1. **Reach well inside the training clips.** How far inside is measured (section 6, step 4),
   not assumed. The decoder must read continuously with the 4 s idle reset off.
2. **Chunk attention with a short reach.** Chunk 16 (0.48 s), RoPE, one chunk of look-ahead on
   the top layer, prosign tokens: the streaming contract, latency and `distillcw-tiny`'s
   operations stay as now, so one family runs in the app (ONNX) and on the CoreS3 (`.dcwt`).
3. **One recipe.** One data mix and one schedule for both sizes; the sizes differ only in
   width (and layers, if the reach allows). Data shares (wide views, channel widths, scene
   kinds) are set from the receive-environment grid (section 5), not from one device's
   operating point.
4. **The sizes.**
   - Host: CPU is not a constraint (a channel takes about 1.6 ms of CPU a second of audio
     now, `app.md`); latency and accuracy are.
   - CoreS3: the streaming state must fit its memory, and a 0.48 s chunk must be decoded with
     time to spare on core 0 (`st96x4`: a model step 251 ms, core 0 29-44% idle); int8
     weights and K/V as now.
   - Whether the CoreS3 model is trained from the teacher (DeepCW) as now or from the host
     model is an option to test (section 6), not a premise.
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
   - First check on the IC-705 what its network audio carries while we transmit: silence, or
     sidetone/QSK audio. With sidetone, the decoder would copy our own CW.
   - If it is silence, the transmit state can be detected from the audio itself (a stretch
     far below the noise floor; told apart from lost packets, which the client also fills
     with silence, `esp32.md`), which makes each `set_tx` duty available without CI-V. Each
     duty is then kept, replaced or dropped by measurement, on the host corpora **and** on the
     CoreS3 (real-time budget and side calls cannot be judged on the host).

## 5. The receive environment assumed

| Part | Assumed | Not assumed |
|---|---|---|
| Radio filter | CW filter of 300, 500 or 1000 Hz, centred near the pitch | NR, NB, APF, PBT shifts, SSB filters |
| Radio AGC | ordinary AGC (fast to slow) or off | |
| Radio audio | the receiver's audio; while we transmit, to be checked (section 4, item 7) | CW messages sent |
| Decoder view | the model's 400-1200 Hz at 3200 Hz (the teacher's contract); a channel of 50 Hz on the CoreS3, 25/50/100 Hz in the app | |

Robustness is required across this, not only at the operating point. Two things make the
bars below well defined:
- **SNR is fixed per station** (in 2500 Hz, as `rigsim` defines it). A wider channel lets in
  more noise, so "CER flat across widths" is required for strong signals (+10 dB and over),
  and at lower SNR the CER is reported, not required flat.
- **The noise estimate is part of what is tested.** It is the 0.9 quantile of 400 frames × 65
  bins; once keyed bins pass about 10% of the bins (a 200 Hz or whole view with a keyed
  station, or several stations) it follows the signal, not the noise. A grid result that
  fails there is a front-end finding; the estimator (quantile, bins used) is a lever to fix.

## 6. The steps

0. **On the IC-705**: record its network audio while we transmit (needs the radio).
1. **Tools** (most do not exist yet):
   - A continuous evaluator for the app's front end (the skimmer's channels, through the
     Python reference engine or `distillcw-cli`); `decode_stream` is the CoreS3's single-station
     front end, and `decode_wifi_eval.py` tunes perfectly.
   - Corpus options: a 300 Hz radio filter (`rigsim` has 500 and 1000); decoder channels of
     200 Hz and the whole view; stretches before a transmission of noise (2-120 s), mute,
     another station or a carrier; disturbances mid-transmission; whole W1AW recordings;
     speeds 8-12 and 35-45 WPM; prosigns.
   - Scoring: characters attributed to stations (for "near" interference), the delay from
     keying to character, recovery time, and confidence (the picker and the 0.6 side-call
     threshold depend on it).
   - Corpora sized so a paired 95% interval is about ±0.5 points (about 4× the 100 QSO
     scenes); `scripts/decode_parallel.py` keeps host runs short.
2. **Baselines**: the app's `st120la` and `st96la_c`, and the CoreS3's `st96x4`, on everything
   in section 7. `st96x4` also without the transmit state on the host, and on the CoreS3.
3. **ROCm speed** ([rocm_speed_plan.md](rocm_speed_plan.md)), then the training speed of each
   candidate width measured (14.3 it/s is st96x4's; wider models are slower, and `--compile`
   on ROCm has given non-finite losses for st120la before).
4. **Reach against clip length, isolated**: one model shape at 2 and at 4 past chunks
   (6.3 and 10.1 s), each trained on `--durations 8,12,12`, on 12 s only, and (if lever B
   exists) on 24 s clips; reset off, scored on section 7's first viewpoint. This decides how
   far inside the clips the reach must stay.
5. **Candidates**, one recipe (section 4, item 3), built from the st96la_c and S3 recipes:
   `--durations 8,12,12`, `--mid-start 0.3`, the noise-reference jitter, look-ahead and
   prosign tokens, with the data shares set after step 2's grid.

   | Name | Size | Shape | Start | Why |
   |---|---|---|---|---|
   | H0 | host | `st120la` with 2 past chunks | fine-tuned from the app's `st120la` | the cheapest; the route already proven on the S3 |
   | H1 | host | width 160, 4 layers, 2 past chunks | from scratch | whether width helps the host |
   | S0 | CoreS3 | `st96x4` as it is | (now) | the baseline |
   | S1 | CoreS3 | `st96x4` | from scratch, the one recipe | the family member |
   | S2 | CoreS3 | `st96x4` | from the host winner as teacher | the option of section 4, item 4 |

   **Lever B, longer clips**, only if step 4 shows that a longer reach needs longer clips and
   the short reach loses at low speed: KL targets for 24 s clips from the teacher run over
   12 s windows every 6 s, keeping the centre frames, as `w1aw.teacher_logprobs` does
   (`w1aw.py`; about 3× the teacher's cost a clip; for pileup clips over `teacher_audio`, the
   wanted station alone). Not DeepCW's own `PosteriorStitcher` (about 7 s windows every second,
   about 20× the cost, and its averaged log-probs are not normalised). The earlier long clips
   (`--long-frac`: CTC only, no teacher) did not remove the stop and hurt strong signals in
   pileups (`training.md` section 9); the difference here is the teacher's targets.
6. **Adoption**: the host winner replaces `apps/distillcw/models/model_stream.onnx`
   (`training.md` section 8); the CoreS3 winner its `.dcwt`. The reset rule
   (`Blob::idle_reset_s`, `deepcw_gui/engine.py`, `core/src/engine.rs`, golden data
   regenerated) follows the measured reach and the clip length of step 4, not a fixed 12 s;
   `blob.rs`'s reach and `training.md` section 3 are corrected to the measured values.

## 7. Evaluation

**How models are judged.** A per-clip evaluation, where every clip starts a fresh decoder on
noise as in training, once said 12.5% where the same pileup audio decoded as one stream said
30.3% (93% without the reset; `docs/ja/wifi_eval.md`, 2026-12-14). So:
- Pass or fail is decided only by evaluations that decode as the device does: one continuous
  stream, the real front end, the idle reset off, audio from `rigsim` (written apart from the
  training generators, though it shares their call and word lists) or recorded. Per-clip
  evaluations (`log.jsonl`, `eval_pileup.py`, `eval_hallucination.py`) stay as regression
  guards.
- `best.pt` is chosen by per-clip sets today. A continuous-stream evaluation of a few minutes
  through the streaming path is added to `train.py`, so the choice of checkpoint sees the
  same thing.
- "Not worse" means the upper end of the paired 95% interval (resampling whole scenes,
  `compare_models.py`) is below +1.0 point; "the same" means the interval lies within ±1.0.

**Viewpoints**, each on continuous streams, for both sizes, int8 and float:

| # | Viewpoint | Measured how | Bar |
|---|---|---|---|
| 1 | What came before | the same transmissions after 2, 4, 8, 16, 30 and 120 s of noise, after a mute, after another station, after a carrier | CER the same as after 2 s; no transmission lost whole |
| 2 | Small shifts | start offsets of 0-480 ms, pitch 400-900 Hz, level ±10 dB / AGC gain | the same; no transmission lost whole |
| 3 | Nothing read that is not there | an hour of noise, QRN, carriers, a neighbour outside the channel | characters an hour, and confident ones, not more than now; no callsign-like word |
| 4 | Recovery | a QRN burst, a carrier, a deep fade, a strong neighbour pumping the AGC, mid-transmission | seconds until characters are right again, not longer than now |
| 5 | Delay | keying to character, from the stream's timing | the distribution not longer than now |
| 6 | Strong signals | +20 dB transmissions inside long streams, prosigns, 35-45 WPM | 0 errors |
| 7 | Speed | 8-12, 12-18, 18-35 WPM, keyer / bug / hand | not worse than now in each band |
| 8 | Operating result | calls copied and wrong calls (CQ and QSO corpora); QSO/h and busted QSOs in the app's demo; side calls on the CoreS3 | not worse |
| 9 | Confidence | wrong characters among those over the picker's and side calls' thresholds | not more than now |
| 10 | Mid-transmission start | a channel opened 1-5 s into a transmission (the 3 s catch-up), reset off | the rest of the transmission read |
| 11 | Real signals | real QSOs recorded from the IC-705's network audio, transcribed by hand | catches gross failures and checks the simulator on large differences; 30 minutes cannot rank models about 1 point apart |
| 12 | The device | the CoreS3 on the fake IC-705 (`fake_radio`): lag, lost blocks, the same text as the host | lag bounded over 100 minutes; text as the host |

**The receive-environment grid**: one station at a fixed SNR; radio filter 300 / 500 /
1000 Hz × decoder channel 50 / 100 / 200 Hz / the whole view × interference none / far (150 Hz
and more, up to +10 dB) / near (within 50 Hz, −10 to +6 dB against the wanted station).
Bars: with none, strong signals 0 errors at every width and CER reported at lower SNR; with
far, read at the channels that exclude it; with near, no character of the other station
copied as the wanted one's (scored by attribution). Results that fail only at wide views are
checked against the noise estimate first (section 5).

The usual numbers stay as context: strong-signal sets 0, W1AW, CPU per channel (host) and
per chunk (CoreS3).
