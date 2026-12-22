# Plan: one decoder design in two sizes (host and CoreS3)

Status: planned 2026-12-17; revised the same day to measure only what can tell candidates
apart and to answer from existing models what they can answer. Step 1 stopped (no speed gain,
[rocm_speed_plan.md](rocm_speed_plan.md)); step 2 answered from the existing corpus (below):
the reach is 2 past chunks and step 3 is skipped. Step 4 done (2026-12-17): H0 and S1 pass
every primary metric (below). Step 5: H0 went into the app and S1 onto the CoreS3; their
successors H0b and S1b (2026-12-18, [training.md](training.md), section 4.2) are the current models.

## 1. The problem

**Two separately grown models.** The desktop skimmer (`apps/distillcw`) and the CoreS3
(`embedded/cores3`) were trained on different recipes and judged on different evaluations.
From now on they are one design: the CoreS3 model is the light member of the family, trained
and judged the same way; only its size and the device's limits differ.

**The skimmer's models can break in a long QSO.** `st120la` (4 layers, 10 past chunks) and
`st96la_c` (6 layers, 10 past chunks) let an output depend on 21.7 s and 32.2 s of past audio
(section 3). Training clips are at most 12 s and start from a zero state, so beyond that these
models run in states the loss never constrained: after a few seconds of noise alone they stop
decoding, even strong signals, and the 4 s idle reset restarts them at the cost of what came
before; the fixed-station `st128la` (6 layers, 10 past chunks) dropped whole words mid-transmission
(`docs/ja/wifi_eval.md`, 2026-12-16).

**The CoreS3's model has the right shape but narrow premises.** `st96x4` has 4 layers and 2
past chunks (6.3 s); at width 120 that shape needed no idle reset (`s3_L2`). But it was trained
with most clips seen through a 40-70 Hz channel, on scenes that are 60% "callers after our CQ,
the strongest is wanted" (`--scene-mix s3`), and scored only with the front end using the
radio's transmit state.

## 2. What the measurements say

From the S3 work (`docs/ja/wifi_eval.md`, 2026-12-16; st120la fine-tuned 50k steps on 8 and 12 s
clips from the S3 model with 6 past chunks; the QSO corpus `data/wifi_qso`, 100 scenes):

| Comparison | CER | Reading |
|---|---|---|
| 10 past chunks → 2 | 21.0 → 21.2% (+0.3, −0.6 to +1.2) | the long reach bought nothing here |
| 2 past chunks → a causal conv of the same span (`st120c`) | 21.2 → 22.6% (+1.3, +0.4 to +2.4) | local attention paid |
| reset off, 10 past chunks | +2.9 (+1.9 to +3.7) | it depends on the reset |
| reset off, 2 past chunks | +0.2 (0.0 to +0.5) | it does not |

On the S3 corpora width 96 and width 120 (both 2 past chunks) scored the same.

So the short reach already works without the reset, and the long reach did not pay. The one
open doubt: with 2 past chunks, transmissions under 18 WPM were +2.8 worse and strong fading
+2.2. Those are two subgroups out of about 30 comparisons (1-2 can be off by chance), and in
`rigsim` slow transmissions are mostly hand keying, so speed and keying are confounded.

What is no longer there: `runs/s3_L10`, `s3_L3` and their starting point `runs/st120la_s3` were
not kept, and neither were the decode logs, so those comparisons cannot be scored again on a new
corpus. Kept: `models/s3/s3L2` (2 past chunks), `models/s3/s3d96` (`st96x4`), the app's
`st120la` (`runs/st120la`, 10 past chunks, a different recipe) and `st96la_c`.

## 3. The reach of a model

Measured from input gradients (the farthest past input frame with a non-zero gradient; the
formula in `training.md` section 3 and `blob.rs` `stacked_context_s` overcounts and is corrected
in step 5):

| Model | Measured past reach |
|---|---|
| 4 layers, 2 past chunks (`st96x4`, `s3L2`) | 6.3 s |
| 4 layers, 3 / 4 past chunks | 8.2 / 10.1 s |
| 4 layers, 10 past chunks (`st120la`) | 21.7 s |
| 6 layers, 10 past chunks (`st96la_c`) | 32.2 s |
| `st120c` (conv mixer) | 7.5 s |

Look-ahead adds one chunk (0.48 s) ahead, nothing behind.

**What follows for evaluation.** Live, the features are normalised by the past 6 s of audio
(`stream_decode.py`, the app, the CoreS3). With the reset off, an output therefore depends on at
most the last reach + 6 s of audio (12.3 s for 2 past chunks, 27.7 s for `st120la`). Anything
earlier cannot change what the model reads: 30 s and 120 s of noise before a transmission are the
same test. (The front ends' own state, the lock and the candidates, can remember longer; that is
the front end's question, not the model's.)

## 4. Requirements, for both sizes

1. **Reach inside the training clips**: the decoder reads continuously with the idle reset off.
2. **Chunk attention with a short reach**: chunk 16 (0.48 s), RoPE, one chunk of look-ahead on
   the top layer, prosign tokens. The streaming contract, latency and `distillcw-tiny`'s
   operations stay as now, so one family runs in the app (ONNX) and on the CoreS3 (`.dcwt`).
3. **One recipe**: one data mix and one schedule for both sizes. A short per-device fine-tune is
   allowed only if the shared recipe loses on that device's corpora.
4. **The sizes.** Host: CPU is not a constraint (about 1.6 ms of CPU per second of audio per
   channel, `app.md`). CoreS3: **the shape is fixed** at `st96x4`'s (width 96, 4 layers, 2 past
   chunks, int8); core 0 is only 29-44% idle with it. Only its training changes.
5. **Low speed and fading** must not get worse than now in either size.

## 5. The steps

Each step says what decides the next.

1. **ROCm speed** ([rocm_speed_plan.md](rocm_speed_plan.md)).
2. **Is the low-speed loss real?** No training. A corpus option in `make_wifi_eval.py` for a speed
   range, with keyer, bug and hand keying each present at every speed (today `rigsim` makes slow
   transmissions mostly hand keying); a QSO corpus under 18 WPM, sized by a pilot for about ±0.5
   on the comparison. Decoded with `decode_stream` (the same front end for both):
   - `s3L2` (2 past chunks, reset off) against the app's `st120la` (10 past chunks) with its 4 s
     reset, as it is used now. This is the decision itself: whether the host can move to the
     short reach without losing slow signals. The recipes differ, so a loss here is not yet
     blamed on the reach.
   - `s3d96` as well, for the CoreS3 baseline.
   Decides: if `s3L2` is not worse at low speed (the upper end of the paired interval below
   +1.0 point), the reach is 2 past chunks for both sizes and step 3 is skipped.

   **Result (2026-12-17), from `data/wifi_qso` as it is.** Before building the slow corpus,
   the existing QSO corpus was decoded with both models (`decode_stream`, int8; logs
   `host_app_reset4`, `host_s3L2_noreset`). Its transmissions under 18 WPM are keyer (14-18)
   and hand (10-18), no bug (`rigsim.WPM_HARD`). `s3L2` without the reset against the app's
   `st120la` with it: all 29.9 → 18.6% (−11.3, −14.2 to −8.7); under 18 WPM (86 transmissions)
   42.5 → 24.3% (−18.2, −23.6 to −13.0); hand keying −17.7 (−23.1 to −12.2); every factor value
   but transmissions under 6 s (−0.7, −4.2 to +2.8) better outside its interval. The upper end
   at low speed is far below +1.0, so the speed-range corpus is not needed for this decision.
   The recipes differ, so this does not say how much of the gain is the reach; the decision
   does not need that. The +2.8 seen earlier was `s3_L10` against `s3_L2`, both on the S3
   recipe, and those runs are gone. `s3d96` (the CoreS3 baseline) was not decoded here; it
   decides nothing at this step.
3. **Only if step 2 shows a loss: reach alone.** From the app's `st120la`, two fine-tunes with
   the same recipe, seed and steps, at 2 and at 4 past chunks (6.3 and 10.1 s), scored as in
   step 2 with the reset off. A second seed only if the difference is within twice its interval.
   If 4 past chunks wins at low speed and reads continuously, the host takes 4 past chunks (the
   CoreS3 stays at 2, requirement 4); if it wins only with the reset, keep 2 and accept the loss
   after asking the user. Longer clips with teacher targets (12 s windows stitched) are not
   planned; they come back only if this step shows a long reach is needed and fails without the
   reset.
4. **Candidates**, one recipe (requirement 3), from the st96la_c and S3 recipes: the reach from
   step 2 or 3, `--durations 8,12,12`, `--mid-start 0.3`, the noise-reference jitter, look-ahead
   and prosign tokens; channel widths and scene kinds from the receive-environment sweep (section 6);
   and `--long-frac` (labelled transmissions with 1-15 s gaps, CTC only; 0.3-0.5 is what has been
   tried), without which the start of an over after a gap of 2-6 s is lost (section 6, "Why").

   | Name | Size | Start | Why |
   |---|---|---|---|
   | H0 | host, width 120, 4 layers | fine-tuned from `s3L2` | already this shape, and 11 points better than the app's `st120la` (step 2); its S3-only premises are what the fine-tune changes |
   | S0 | CoreS3, `st96x4` | `s3d96` as it is | the baseline |
   | S1 | CoreS3, `st96x4` | fine-tuned from `s3d96` on the one recipe | the family member |

   Not built unless needed: a wider host model (widths 96 and 120 scored the same; only if H0
   fails a primary metric), `st96x4` from scratch (only if S1's fine-tune does not move it), and
   `st96x4` taught by the host model (only if S1 loses to S0; it needs a loader for a streaming
   teacher and its 46-class output folded for `prosign.fold_kd`).

   **Decision points.** H0 fails the primary metrics with the reset off: keep `st120la` with
   its reset in the app. S1 loses to S0: keep S0, then try the options above. H0 wins but not
   at low speed: decide with the user.

   **Result (2026-12-17).** Both fine-tuned 10k steps on the S3 recipe (`models/s3/finetune.sh`
   without `--compile-mode`) plus `--long-frac 0.3 --long-dur 36`: H0 from `s3L2` (seed 43,
   `runs/h0_long`), S1 from `s3d96` (seed 44, `runs/s1_long`). Scored with `decode_stream`
   (int8, reset off) against the parent, paired (95% interval from resampling scenes):

   | Primary metric | H0 (`best.pt`, step 6k) vs `s3L2` | S1 (step 10k) vs `s3d96` |
   |---|---|---|
   | 1. strong (`wifi_strong`), errors | 248 → 4 (6.8 → 0.1%) | 331 → 7 (9.1 → 0.2%) |
   | 2. QSO (`wifi_qso`) CER | 18.6 → 18.1 (−0.4, −1.0 to +0.1) | 18.6 → 18.5 (−0.1, −0.7 to +0.6) |
   | 3. lead (`wifi_lead`): ~4 s gap / 13 s noise / 13 s carrier | 7.7 / 0 / 4.4 → 0 / 0 / 0% | 8.1 / 0 / 6.8 → 0 / 0 / 0% |
   | 4. CQ (`wifi_cq`) CER; demo QSO/h | −0.2 (−0.8 to +0.5); 182.4 against 184.8 (`s3L2`) and 177.6 (the app), 0 busted | +0.2 (−0.3 to +0.6), calls 142 → 147 of 212 |

   The gap sweep (section 6, "Why") at 3-4 s: 3 characters → 0.1 or less for both. In the QSO
   corpus the gain is where the loss was (transmissions 6-12.3 s after the previous one: −6.0
   and −7.1, outside the interval); elsewhere nothing moves outside ±1.0. The demo's paired
   difference against `s3L2` is −2.4 QSO/h (about −11 to +6; one QSO in 10 minutes is 6 QSO/h).
   The remaining strong-signal errors are single characters, one per over, none at the start.

   S1 is taken at step 10k, not `best.pt` (step 2k): `best.pt` passed metrics 1-3 (15 strong
   errors) but not 4 (CQ +0.4, −0.4 to +1.2; SNR −5..0 +2.2 outside its interval); step 10k
   passes all of them. `--select strong` picked step 2k over a one-character difference on the
   in-training clean set, which is too small to tell these checkpoints apart, as with `s3L2`
   (section 6). Still worse than S0 at SNR under −5 in the CQ corpus (+1.6, +0.7 to +2.8; 6
   characters), within the margin of metric 4 overall.

   Scorer fix found on the way: `score_wifi_eval.py` read a log without any `|` (a corpus
   without new lines, such as `wifi_strong`) as an old log and split portable calls at `/`;
   now only logs written before 2026-12-15 are read that way. The strong-corpus figures above
   and below are rescored (`s3L2` 7.5 → 6.8%).
5. **Adoption**: H0 replaces `apps/distillcw/models/model_stream.onnx` (`training.md` section 8),
   S1 the CoreS3's `.dcwt`. The idle reset is removed where the reach allows it
   (`Blob::idle_reset_s`, `deepcw_gui/engine.py`, `core/src/engine.rs`, golden data
   regenerated); `blob.rs`'s reach and `training.md` section 3 get the measured values. Before
   adoption, the winner alone: int8 against float, the device (viewpoint 8), and the front-end
   viewpoints (9).

   **Done (2026-12-17).** H0 is `apps/distillcw/models/model_stream.onnx` (checked chunked
   against whole: 1.4e-5, argmax 100%; golden data regenerated). The reset is not removed but
   decided from the model, as the CoreS3 already did: `Meta::needs_idle_reset` in
   `core/src/engine.rs` and `stream_decode.needs_idle_reset` in `deepcw_gui/engine.py` skip it
   when the stacked context is within 12 s (H0: 7.4 s; the old `st120la` and st96la_c keep it).
   The demo with the new default gives the same QSO/h as with `--no-reset`. Int8 against
   float: the corpora were scored on the int8 path and the demo on float ONNX, both passing.
   S1 was also scored through the CoreS3's front-end settings (`models/s3/README.md`) and
   passes; both checkpoints are kept in `models/s3/h0` and `models/s3/s1`, and the tiny port
   matches ONNX Runtime for both. S1 on the device (viewpoint 8; `docs/en/esp32.md`, stage 4):
   the delay as `s3d96`'s in the same 5 minutes (over 0.8 s for about 12 s, 1.6 s at most; 83 s
   and 3.0 s at most over 20 minutes), and the board's text as close to the host's as
   `s3d96`'s; S1 is flashed. Not done: the front-end viewpoints (9).

## 6. Evaluation

**How models are judged.** A per-clip evaluation, where every clip starts a fresh decoder on
noise, once said 12.5% where the same audio decoded as one stream said 30.3%
(`docs/ja/wifi_eval.md`, 2026-12-14). So pass or fail is decided only on whole continuous
streams, through a real front end, the idle reset off, with audio from `rigsim` or recorded.
Per-clip evaluations (`log.jsonl`, `eval_pileup.py`, `eval_hallucination.py`) stay as regression
guards. `best.pt` stays chosen by strong-signal CER (`--select strong`); since it has picked early
steps (s3L2: 14k of 50k), the final EMA weights are scored too.

Tools needed: the speed-range corpus option (step 2); a continuous evaluator through the app's
front end (`distillcw-cli`), beside `decode_stream`, for the host candidates; stretches of noise,
mute, another station or a carrier before a transmission (viewpoint 1); a 300 Hz radio filter
(`rigsim` has 500 and 1000) and 25 Hz decoder channels (the sweep).

**Primary metrics, fixed before any run** (both sizes; pass/fail):
1. Strong signals: 0 errors on +20 dB transmissions, prosigns and 35-45 WPM inside long streams.
2. QSO corpus CER, paired against the current model: the upper end of the 95% interval
   (resampling whole scenes, `compare_models.py`) below +1.0 point.
3. What came before: CER after a stretch of noise longer than reach + 6 s (section 3) against
   after 2 s, reset off, paired interval within ±1.0 point; no transmission lost whole.
4. CQ corpus calls copied (CoreS3) / QSO/h in the app's demo (host): not worse, as in 2.

A secondary result counts against a model only if its interval excludes the margin and it
repeats on a second seed or corpus. Corpora are sized by a pilot for about ±0.5 on the
comparisons they serve (±0.9 and ±0.25 have both been seen on 100 scenes).

**Viewpoints.** Only what can differ between candidates is measured on every candidate; what
the architecture fixes (the delay: chunk and look-ahead, the same for all) is not.

| # | Viewpoint | Measured how | Bar |
|---|---|---|---|
| 1 | What came before | 2, 4, 8 s and one stretch past reach + 6 s of noise; a mute, another station, a carrier | primary metric 3 |
| 2 | Strong signals | as primary metric 1 | 0 errors |
| 3 | Speed and keying | under 12, 12-18, 18-25, 25 WPM and over; keyer / bug / hand | each band not worse (interval as metric 2) |
| 4 | Nothing read that is not there | an hour of noise, QRN, carriers | characters an hour (Poisson interval) not above now's; no callsign-like word |
| 5 | Recovery | a QRN burst, a carrier, a deep fade mid-transmission | median and 90th percentile of the seconds until characters are right again, not over now's +0.5 s |
| 6 | Operating result | calls copied and wrong (CQ and QSO corpora); QSO/h and busted QSOs in the app's demo | primary metric 4; busted 0 |
| 7 | Real signals | real QSOs from the IC-705's network audio, transcribed by hand | gross failures only (30 minutes cannot rank models 1 point apart) |
| 8 | The device (winner) | the CoreS3 on `fake_radio`, the CQ corpus | lag bounded; the same text as the host while the lag is under `hurry_s` |
| 9 | Front end (winner) | start offsets 0-480 ms, pitch 400-900 Hz, level ±10 dB; a channel opened 1-5 s into a transmission; wrong characters above the picker's and side calls' thresholds | not worse than now |

**The receive-environment sweep** (on the baselines in step 2; it sets the recipe's channel
widths and scene kinds). One factor at a time around the operating point (500 Hz filter, the
device's channel, no interference): radio filter 300 / 500 / 1000 Hz; decoder channel 25 / 50 /
100 Hz; interference none / far (150 Hz and more) / near (within 50 Hz). Seven cells, not the full
cross; a cross of two factors only where each moves CER beyond its interval. Wider channels (200 Hz,
the whole view) are outside training and not used to judge anything.

**Tools built (2026-12-17).** Of the tools above, only what the existing ones could not
measure: `make_wifi_eval.py --strong N` (primary metric 1: +20 dB, clean, a keyer at 20-45 WPM,
overs with prosigns 2-6 s apart; `data/wifi_strong`, 30 scenes, seed 808) and `--lead N`
(primary metric 3: one over after ~4 s of noise, after 13 s more, and after a 13 s carrier, from
the same seed; `data/wifi_lead`, 40 triples, seed 909); both put the station on the pitch so the
front end's lock is not moved between scenes. `compare_models.py` gained the factors `before`
(seconds since the wanted station's previous transmission, our muted transmissions left out)
and `qrm` (distance to the nearest other station or carrier), and error counts. Not built: the
decoder-channel sweep (the app and the CoreS3 both use 50 Hz), the 300 Hz radio filter, the
continuous evaluator through the app's front end (the winner only, step 5).

**Found with them: the start of an over after a short gap is lost.** `s3L2`, reset off: 13 s
of noise before an over, 0 errors in 40 overs; the same overs ~4 s after another over, 7.7% CER;
the strong corpus 6.8% (7.5% before the scorer fix in step 4), nearly all of it the first ~1 s
of overs that start 2-6 s after the
previous one ended (`G0ZNZ DE` read as `NZ DE`), and no word space for the gap. It is the model:
`--fixed` (no lock decisions) changes nothing, and running a whole scene at once with whole-scene
normalisation (as in training) loses the same characters. The app's `st120la` loses about 5 s.

**Why.** Hypotheses first, each with what would show it: (H1) the training data never has
labelled text after a gap longer than ~1.5 s, so with the earlier transmission still in the
model's context such a gap is unseen; (H2) a learned "K, KN, SK end the over"; (H3) the
streaming normalisation or the rig's AGC; (H4) the streaming code. Reading settled part of it:
in both models' recipes the only labelled text after a gap is the zero-beat tail-ender, 0.3-1.5 s
after the wanted station (`pileup.py`); `synth.make_long_clip` (1-15 s gaps) is used only with
`--long-frac`, which was 0 for `s3L2` and `st120la`. Whole-scene inference already excluded the
normalisation and the streaming code. A sweep on clean synthetic clips (no rig, no AGC; whole
clip at once; 20 clips per cell; the first transmission ends in `K` or in the ordinary `R`;
characters lost at the start of the second):

| Gap (s) | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 | 8 | 10 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|
| `s3L2` | 0 | 0 | 0 | 0.1 | 3.2 | 3.0 | 0 | 0 | 0 | 0 |
| `st120la` | 0 | 0.1 | 1.3 | 4.3 | 9.4 | 12.3 | 11.2 | 9.8 | 9.2 | 8.8 |
| `st96la_c` | 9.2 | 10.8 | 11.1 | 9.4 | 8.8 | 8.8 | 6.2 | 4.5 | 4.8 | 5.4 |
| `st96la_l` (+4k steps, `--long-frac 0.3`) | 0 | 0 | 0 | 0 | 0 | 0 | 0.6 | 0 | 0.1 | 0 |
| `st96la_l50` (+20k steps, `--long-frac 0.5`) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

(`K` row shown; `R` within 0.5 of it everywhere.) H1 holds: no loss up to the gaps seen in
training, a loss beyond them while the earlier transmission is still in context (`s3L2` clears it
by 6 s, `st120la` still loses at 13 s), and the long clips remove it. H2 is rejected (`K` and `R`
the same), H3 too (no rig, whole-clip normalisation), H4 by whole-scene inference. Not explained:
`st96la_c` loses characters even after 0.5 s; the long clips remove that as well. The
candidates take `--long-frac` (step 4).

**Viewpoint 4: what is read when nothing is there (2026-12-17).** `make_wifi_eval.py --empty`
makes scenes with no station: flat noise, QRN, noise steps, and flat noise with unkeyed
carriers (2-20 s tune-ups, half within 40 Hz of the pitch, −5 to +20 dB); `count_false.py`
counts characters an hour by kind. `data/wifi_empty` (seed 1010, 15 minutes of each kind),
`decode_stream`, the app's `st120la` with its reset, the others without: in 45 minutes of
noise no model read a single character, so taking the reset away let nothing through. On
carriers every model reads something, mostly `0` (a carrier is one long dash run), and no
callsign-like word: characters an hour `st120la` 88, `s3L2` 132, H0 164, `s3d96` 116, S1 108;
a second corpus of carriers only (`data/wifi_empty2`, seed 1011, 30 minutes, 76 carriers)
gave `st120la` 76, `s3L2` 40, H0 108. H0 reads more than both, on both corpora (per carrier,
against `s3L2`: more on 10, fewer on 2); S1 does not. One scene (a +8 dB carrier 190 Hz off
the lock, AGC mid) made all five read a long string of garbage. No training data has a
carrier (`synth`, `pileup`, `channel`): no model was taught that a carrier is nothing, and
how often each reads one varies from run to run. The fix is in the data (carriers labelled
as nothing), for both sizes.

**The fix (2026-12-17).** `--long-carrier 0.5`: a stretch of noise of 3 s or more in a long
clip holds, half the time, an unkeyed carrier (1-20 s, −5 to +20 dB, half within 40 Hz of the
channel pitch) labelled as nothing; long clips are CTC only, so the teacher's reading of a
carrier is never taught. H0 and S1 fine-tuned 4k steps more with it (seeds 45 and 46; the
final EMA weights), now H0 and S1 in `models/s3/` and the app. Carriers an hour, second
corpus: H0 108 → 10, S1 42 → 6 (`st120la` 76, `s3d96` 32); first corpus: only the one
garbage scene is left (64 each), still read by all models; noise still nothing. The primary
metrics against the previous H0 and S1: strong 4 → 2 and 7 → 3 errors; lead 0; QSO −0.3
(−0.7 to +0.1) and −0.1 (−0.6 to +0.4); CQ +0.3 (−0.2 to +0.7) and −0.2 (−0.7 to +0.3); demo
178.8 QSO/h against 182.4 (paired −3.6, about −13 to +5), 0 busted. On the CoreS3 S1 boots and
decodes as before (a step 288 ms at worst). Left: the garbage scene (a strong carrier 190 Hz
off the lock with AGC mid), shared by every model.

**The garbage scene was the resampler (2026-12-17).** Not the models: the scene alone, or with
noise before or after it, and with the lock fixed, gave the same garbage, and stronger carriers
further off did not. In the audio at the decoder's input there was a weak tone at 707 Hz, the
lock's frequency, that the 8 kHz recording does not have: an image of the 891.8 Hz carrier at
1600 − 891.8 Hz. The resampler (`deepcw_gui/audio.py`, `core/src/resample.rs`,
`tiny/src/resample.rs`) low-passed at 1500 Hz and then interpolated linearly onto the 3200 Hz
grid; at 8 kHz the interpolation leaves the image at 8000 − f, which folds to 1600 − f: −40 dB
for 500 Hz, −30 dB for 900 Hz, −23 dB for 1300 Hz (44.1 kHz −61 to −80 dB, 48 kHz none, the
ratio being whole). With AGC pulling the noise down under the carrier, the −30 dB image stood
above the noise at the pitch. This touches the IC-705's network audio (8 kHz, the CoreS3) and
the Wi-Fi corpora (8 kHz); the app's 48 kHz sound card and the training data (made at 3200 Hz)
are not touched. Now each output sample is the low-passed input evaluated at its own instant,
from a table of phase filters (8 kHz: 2 phases of 44 coefficients, fewer products than before);
images −118 dB or lower at every rate tried. The three ports agree (golden data now has an
8 kHz case). H0 and S1 again, `decode_stream`, paired against the old resampler: first carrier
corpus 64 → 0 and 64 → 4 characters an hour, second 10 → 2 and 6 → 0; strong, lead unchanged
(2 and 3 errors; 0); QSO +0.0 (−0.2 to +0.1) and +0.2 (−0.1 to +0.6); CQ +0.1 (−0.1 to +0.3)
and +0.0 (−0.2 to +0.2). S1's QSO rises in two cells (QRM 50-150 Hz +0.3, SNR 0-10 dB +0.6,
intervals just above 0), on one corpus only, so by the plan's rule it does not count.

**Viewpoint 5: recovery (2026-12-17).** `scripts/recovery.py`: one station (keyer, 18-30 WPM,
0 to +15 dB) sends about 30 s; 6-14 s in, a burst of static (0.5-2 s), an unkeyed carrier
within 20 Hz of it and up to 3 times its level (1-5 s), or a 30 dB fade (1-4 s). Recovery is
from the disturbance's end to the start, in the keying, of the first word read right and
followed by another read right; float streaming ONNX, 40 scenes of each kind, paired. Median
/ 90th percentile (s):

| Disturbance | app's old `st120la` (reset) → H0 | `s3d96` → S1 |
|---|---|---|
| static | 1.72 / 6.71 → 1.64 / 3.93 | 1.64 / 3.93 → 1.64 / 3.87 |
| carrier | 13.09 / 16.71 → 3.58 / 7.08 | 5.98 / 7.72 → 3.33 / 7.12 |
| fade | 6.57 / 15.54 → 1.18 / 2.77 | 3.90 / 6.18 → 1.27 / 3.40 |

No value is worse; carrier and fade are shorter outside their intervals for both. The old
model, once the station is gone for a few seconds, does not pick it up again mid-transmission
even after its resets (the weakness `--mid-start` was for), so it lost the rest of the
transmission in most carrier scenes.

## 7. Not in this plan

**Audio-only front end.** The CoreS3's front end uses the radio's transmit state (`front.rs`
`set_tx`) for much more than the noise estimate: dropping the lock and candidates, `rx_from`,
the lead after transmitting, core 0's catch-up time, side calls, partner hold, `strong_cq`; the
app's demo resets its decoders when our transmission ends. Making it work from the audio alone
starts by recording what the IC-705's network audio carries while we transmit (silence, or
sidetone that the decoder would copy) and how its AGC recovers, which then sets `rigsim`'s mute
model (exact zeros today). That is a front-end and keyer design, planned on its own; this plan
keeps the front ends as they are and judges models through them.
