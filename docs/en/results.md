# Results

[日本語](../ja/results.md)

Measurements of the models and of the DistillCW programs, each section dated; within a section
the latest figures come last. How the models got here is in [training.md](training.md),
section 4, and [model_family_plan.md](model_family_plan.md) (2026-12-17 on); before that, in the
Japanese notes ([docs/ja/notes.md](../ja/notes.md)). What each release changed is in
[CHANGELOG.md](../../CHANGELOG.md).

## Decode accuracy (2026-12-17)

The models:

- **H0**: the desktop app's model (`st120la`, 2 past chunks, long clips, carrier fine-tune).
- **S1**: the CoreS3's model (`st96x4`, the same recipe).
- **old app**: the app's previous model (`st120la`, 10 past chunks, reset after 4 s with no
  character).
- **s3L2** and **s3d96**: the CoreS3 models before H0 and S1.

How they were measured:

- The Wi-Fi corpora (`make_wifi_eval.py`: rig simulation, 8 kHz, as the IC-705's network
  audio) through `decode_stream`, the CoreS3's pipeline with int8 weights.
- The resampler is the one with phase filters, for every model.
- S1 and s3d96 use the CoreS3's front-end flags (`--rx-pitch --lead-relock --strongest
  --accumulate`).
- No reset, except the old app (4 s).
- Character error rate (CER, %), paired by scene with `compare_models.py`. Intervals are 95%
  bootstrap intervals of the difference against H0 or S1; * marks one that excludes 0.
- Callsigns are counted each time one is sent: a copy is right only with no error inside it
  (`score_wifi_eval.py`, since 2026-12-18). Before, a call sent twice in one transmission was
  right if either copy was, which hid errors (in the strong corpora 46% of transmissions send
  a call twice: a ragchew over opens and closes with both calls); call counts in older
  documents (esp32.md, model_family_plan.md) are the old count.

### CER by corpus

| Corpus | old app | s3L2 | **H0** | s3d96 | **S1** |
|---|---|---|---|---|---|
| Strong (≥ 10 dB, 104 transmissions) | 36.2 | 6.9 | **0.1** | 9.2 | **0.1** |
| Start of an over after noise (120) | 30.0 | 4.1 | **0.0** | 4.9 | **0.0** |
| QSO (386) | 30.2 | 18.5 | **17.8** | 20.2 | **20.0** |
| QSO partner calls right, of 621 | 320 | 412 | **421** | 393 | **407** |
| CQ (325) | 17.9 | 14.2 | **14.5** | 14.3 | **14.1** |

- **H0 against the old app:** better on every corpus (strong −36.1*, start −30.0*, QSO −12.4*,
  CQ −3.4*).
- **H0 against s3L2:** strong −6.8*, start −4.1*, QSO −0.8* (−1.3 to −0.2); CQ +0.3 (−0.2 to
  +0.8).
- **S1 against s3d96:** strong −9.1*, start −4.9*; QSO −0.3 (−0.8 to +0.3), CQ −0.2 (−0.7 to
  +0.4).

### Characters read with no station (an hour)

| | old app | s3L2 | **H0** | s3d96 | **S1** |
|---|---|---|---|---|---|
| Noise only (white, QRN, steps; 45 min) | 0 | 0 | **0** | 0 | **0** |
| Carriers, corpus 1 (`data/wifi_empty`) | 60 | 32 | **0** | 32 | **4** |
| Carriers, corpus 2 (`data/wifi_empty2`, 76 carriers) | 66 | 20 | **2** | 22 | **0** |

No model read a callsign-like word.

### Recovery after a disturbance

`scripts/recovery.py`: seconds until the decoder reads right again; median / 90th percentile;
float ONNX.

| | old app → H0 | s3d96 → S1 |
|---|---|---|
| Static | 1.72/6.71 → 1.64/3.93 | 1.64/3.93 → 1.64/3.87 |
| Carrier | 13.09/16.71 → 3.58/7.08 | 5.98/7.72 → 3.33/7.12 |
| 30 dB fade | 6.57/15.54 → 1.18/2.77 | 3.90/6.18 → 1.27/3.40 |

### Other checks

- **App demo** (10 seeds): H0 178.8 QSO/h, the old app 177.6; 0 busted.
- **On the CoreS3** (S1, 20 minutes of the CQ corpus via `fake_radio`): board 10.9%, host 11.4%.

### Where errors remain

H0 on the QSO corpus:

- signals below −5 dB: 30.0%;
- co-channel QRM within 50 Hz: 31.4%.

Every model is about the same on both, so they set the next work.

- **QRM within 150 Hz is mostly the front end's.** With the channel at the wanted station's
  true frequency (clips around each transmission, whole-clip noise estimate), H0 reads 19.4%
  within 50 Hz and 12.4% at 50-150 Hz, against 31.1% and 21.0% through the CoreS3's front end;
  the transmissions where the lock sat on another station hold 42% of all errors. Keeping the
  QSO partner by its last word (`esp32.md`, stage 4) takes QSO from 20.0% to 18.3% (S1) and
  17.8% to 15.8% (H0), CQ unchanged.
- **Weak signals are the model's.** With the true frequency H0 still reads 27.7% below −5 dB,
  and the teacher does worse (35.5%), so distilling harder will not help. Paired scenes
  (one keyer, no QRM, the channel at its frequency, H0 streaming) show the cause is fading,
  not the SNR or the AGC: with no fading H0 reads 0.6% at −8 dB, 1.1% at −10, 3.4% at −12,
  11.7% at −14 and 32% at −16, and an AGC (slow or fast) changes nothing; at −8 dB Watterson
  fading gives 14.6% (good), 16.4% (moderate), 24.1% (poor) and 73% (flutter), QRN 11.4%, a
  hand key 3.7%. Reading each moment at its own SNR, with the curve above, a Rayleigh fade
  costs 13.3% at −8 dB on average (19.7% at −10, 28.3% at −12): good and moderate fading are
  within 1-5 points of that, poor fading 11 points above it, flutter far above. Single-station
  training clips have slow QSB only; Watterson fading is in the pileup scenes alone.
- **Fading in the long clips (2026-12-17).** H0 and S1 fine-tuned 4k steps more with
  `--long-fading 0.5` (`runs/train_fad.sh`, seeds 47 and 48; final EMA): call them H0f and S1f.
  Paired scenes at −8 dB (H0 → H0f, S1 → S1f): poor fading 24.1 → 18.0% and 23.1 → 16.1%,
  moderate 16.4 → 14.1% and 15.0 → 13.0%, QRN 11.4 → 8.0% and 9.8 → 6.7%; good and deep QSB
  unchanged, no fading 0.6 → 0.8% and 0.7 → 0.8%. Corpora (paired): QSO −0.8 (−1.5 to −0.2) and
  −0.7 (−1.2 to −0.1), below −5 dB −1.7 and −1.0; CQ −0.8 (−1.5 to −0.1) and −0.4 (−1.0 to +0.1);
  start of an over 0 and 0; carriers an hour 0 and 0; demo (H0f) 184.8 QSO/h against 178.2
  (paired +6.6, −2.4 to +16.8), 0 busted; streaming check 2.5e-5. Strong signals: on the first
  corpus H0f 2 → 1 errors, S1f 3 → 7 (`R R` read as one `R` three times, +0.1, 0.0 to +0.2); on
  a second one (`data/wifi_strong2`, seed 1012, 60 scenes) S1f 19 → 22 (within the interval)
  and H0f 14 → 20 (+0.1, 0.0 to +0.2), all of H0f's in one 45 wpm station (`EA8TK` read as
  `EA8TQ` three times, which S1 and S1f also miss twice). Neither repeats on the other corpus.
- **Flutter, A/B (2026-12-17).** B = A (H0f, S1f) with 10% of the faded transmissions under
  auroral flutter (`--long-flutter 0.1`, `runs/train_flt.sh`, same seeds). Paired scenes,
  flutter at −8 dB: H0 64.1 → 40.3%, S1 62.8 → 36.9%; at −3 dB 44.1 → 17.5% and 41.1 →
  15.9%; other fading, QRN and no fading within a point. Corpora B against A: QSO −0.7 (−2.2 to
  +0.4) and −1.7 (−3.5 to −0.2), CQ +0.2 and −0.1, start of an over 0, carriers 2 an hour
  (0 before, within the interval). Strong signals on three corpora (a third one,
  `data/wifi_strong3`, seed 1013): B equals A on each.
- **S1 with fading reads `R R` as `R`.** Against S1, S1f and S1's B make +0.1 point more errors
  on strong signals in all three corpora (significant on two): 13 of their new errors are a
  doubled `R` or `E` (`R R`, `E E E E`) read once. H0 does not. Words sent twice in the long
  clips (`--long-repeat 0.3`, half of them `R R`, `E E`, `TU TU`, `5NN 5NN` or `599 599`; no
  training word is a lone R or E) cut those to 8 but left the +0.1 (3 → 6, 19 → 25, 248 → 255),
  with QSO −2.3 and fading as B. Strong signals come first, so the CoreS3 keeps S1. (The
  reading was wrong: the first `R` of a transmission is the one lost, and the cause is the
  BatchNorm statistics saved with the EMA weights; see the next CoreS3 section.)
- **Adopted:** H0's B is the app's model (`models/s3/h0`, `apps/distillcw/models`); demo 180.6
  QSO/h against 178.2 (paired +2.4, −9.6 to +15.0), 0 busted.

## The model against DeepCW, per clip (2026-12-18)

The README's model table, measured again for H0b with the same code for all three
(`python -m deepcw_distill.evaluate` on the fixed synthetic set, one 11.5 s window per clip;
`scripts/eval_pileup.py --clips 96 --prefilter 50`; whole-window ONNX `export/h0_flt.onnx`,
`export/st96la_c.onnx`, DeepCW's `model.onnx`):

| | H0b | st96la_c | DeepCW |
|---|---|---|---|
| +20 dB, 300 clips: CER (clips misread) | 0.05% (1) | 0 | 0 |
| −14 / −15 / −16 dB, 80 clips each | 6.3 / 14.0 / 26.1% | 6.6 / 16.0 / 27.2% | 6.8 / 19.7 / 42.3% |
| Wanted call right through 50 Hz: QSO clean / −10 dB / QRM | 100 / 80 / 91.7% | 85.7 / 80 / 91.7% | 85.7 / 60 / 83.3% |
| 3 / 6 / 10-station pileup | 93.7 / 87.5 / 76.0% | 88.4 / 82.3 / 77.1% | 72.6 / 78.1 / 59.4% |
| Strong / weak wanted station | 95.8 / 69.8% | 99.0 / 63.5% | 79.2 / 54.2% |
| Streaming state; CPU per second of audio | 41,703 values; 1.5 ms | 196,519; 1.9 ms | — |

- H0b's strong-signal miss is `I?1TV AA7QB` read `I?1TAA7QB` (a `V` and the word gap lost);
  the streaming decoder gives the same. Through the streaming decoder st96la_c misses two word
  gaps on the same 300 clips (`71 UP` → `71UP`, `N7Y G` → `N7YG`).
- With a strong wanted station in a pileup H0b is 3 clips of 96 behind st96la_c (CER 1.2
  against 0.2%). These per-clip scores start a fresh model on every 12 s window, unlike the
  app's continuous streams, where H0b's strong-signal errors were measured (decode accuracy
  above).
- st96la_c's earlier figures (14.1 / 27.9% at −15 / −16 dB, 83.3% in 10-station pileups; DeepCW
  18.5 / 45.8%, 66.2%) came from the evaluation of 2026-12-12 and are not reproduced by today's
  code; the README now gives today's figures for all three.

## Pileup demo: how far rules go (2026-12-17)

`distillcw-cli --demo 10`, 10 callers unless said, 30 seeds (0-29), paired by seed with a
bootstrap 95% interval; every run below has 0 busted QSOs.

| | QSO/h |
|---|---|
| The release's model (st96la_c) and picker (θ 0.9, no "TU alone after a correction") | 161.6 |
| st96la_c, today's picker | 162.4 |
| H0b (the app), today's picker | 175.4 |
| **H0b, words end on a quiet channel while we wait for calls (now the default)** | **182.8** |
| Oracle decoder | 277.4 |

The 174.6 QSO/h that `notes.md` gives for st96la_c with θ 0.7 does not come back: with the
code of that day (e9628fd) and today's, it is 162-164 on these seeds.

- **Where the time goes.** Per QSO the oracle takes 12.9 s, H0b 19.9 s: about 3.3 s go to
  answering a wrong call, AGN? and partial calls (mostly calls copied with another caller
  within 60 Hz), 1.3 s to answering later after the call ends (the 1.5 s word gap), 1.1 s to
  the exchange.
- **The decoder changed, the rules did not get in the way.** H0b reads more calls at 0.97 or
  more (224 against 178 on 10 seeds) and fewer of them are wrong (2.2% against 4.5%); between
  0.7 and 0.9 more are wrong (40% against 32%). Undoing the rules tuned on st96la_c one at a
  time changes nothing (θ 0.9, TU after a correction, call-twice credit: +0.4 each, intervals
  across 0): θ 0.9 trades 40 wrong calls for 49 more AGN?.
- **Adopted: a quiet channel ends a call (`DISTILLCW_QUIET_CALLS`, default on; `=0` off).**
  While we wait for calls, a word also ends once its channel has been quiet for 3 dits
  (`DISTILLCW_QUIET_DITS`, at least 0.2 s), so we answer 0.6 s after the call ends instead of
  1.3 s. +7.4 (+1.2 to +13.2) on seeds 0-29, +5.0 (−0.8 to +10.6) on seeds 30-59; with 3
  callers +12.6 (+4.6 to +20.8). The same in the exchange busts QSOs: a call sent back
  (`PY4ASY`) ended early as `PY4A` confirmed the `PY4A` we had sent.
- **Not adopted.** Closing the exchange on a report still being copied on a quiet channel
  (`DISTILLCW_EARLY_EXCH`): +5.0 and +3.0 on seeds 0-29 (10 and 3 callers), +3.8 and −4.6 with
  one bust on seeds 30-59. `--prefer-clear`, `--crowd 60`, `--conf-first`,
  `--reliable-first`, θ 0.6 or 0.8, `DISTILLCW_LOOSE_REPORT`: −2 to +2; a shorter word gap
  (1.0 s −14, 0.8 s −53), `--no-late` −6, `DISTILLCW_LOCKOVER` −4, `--shortcut 0.9` busts.
- **What is left is the model's.** Every picker rule trades a wrong call for an AGN? or the
  other way: the calls copied wrong next to another caller within 60 Hz are wrong in the
  copy itself. 190-200 QSO/h needs the decoder to read those better.
- **A pileup fine-tune of H0b, not adopted (2026-12-17).** H0b 4k steps more on the
  skimmer's scenes (`--scene-mix skimmer`, `runs/train_pile.sh`): A plain, B with 30% zero-beat
  pileups (`--zerobeat-frac 0.3 --zb-no-kd`). Demo against H0b: A +1.2 and −4.0 QSO/h (10 and 3
  callers), B +4.8 and +0.6, every interval across 0. Strong-signal errors rose on all three
  corpora (A 1 → 4, 24 → 32, 247 → 250; B 1 → 3, 24 → 27, 247 → 250).
- **Single mode with H0b (2026-12-18).** `--demo 10 --few` (3 callers at once), seeds 0-59:
  oracle 134.1, st96la_c 119.7, H0b with quiet-channel word ends off 123.1, H0b as shipped
  123.4 QSO/h, 0 busted each. H0b against st96la_c +3.7 (−3.6 to +10.9); quiet-channel word
  ends against off +0.3 (−6.6 to +7.0): within noise, kept on, as in the pileup. H0b gives
  fewer AGN? than st96la_c (360 against 436) and the same wrong picks (159 against 155); with
  word ends on, more partial calls (272 against 156) and wrong picks (159 against 142), offset
  by answering sooner. The 119.9 of `notes.md` (st96la_c, oracle 138.6) was an older binary.

### From the release to now, with the app's own settings (2026-12-18)

The app (the GUI, demo and live) picks with `reliable_first` and no credit for a call copied
twice (`gui/src-tauri/src/main.rs: picker_rule`); `distillcw-cli` does not unless given
`--reliable-first --no-twice`, and the rows above were run without them. Everything else the
CLI demo does is the app's (engine settings, θ by mode, single-mode lock, callers' rate, our
speed, callsigns, audio path); the GUI's `DISTILLCW_QUIET=1` changes nothing in the demo while
quiet-channel word ends are on (same output, seeds 0-1, both modes). The release
(distillcw-v0.1.0) picked with θ 0.9 in both modes, a call copied twice accepted, the earliest
call (or one 15 dB stronger), which is the CLI's default picker today; its exchange is not
the same (later commits made corrections safer) and neither are the callers (they resend
their call until we send it right; most at zero beat), so "release" below is its model and
picker in today's demo.

| `--demo 10`, paired by seed | Single (3 callers, seeds 0-59) | Pileup (10 callers, 0-29) |
|---|---|---|
| a. Release: st96la_c, `--theta 0.9`, `DISTILLCW_TU_AFTER_CORR=0 DISTILLCW_QUIET_CALLS=0` | 103.7 (1 busted) | 161.6 |
| b. st96la_c, the app's picker (`--reliable-first --no-twice`) | 120.2 | 172.4 |
| **c. H0b, the app's picker (the app now)** | **123.5** | **182.2** |
| Picker, b − a | +16.5 (+9.3 to +23.8) | +10.8 (+2.4 to +19.0) |
| Model, c − b | +3.3 (−4.1 to +10.6) | +9.8 (+2.0 to +17.6) |
| Total, c − a | **+19.8 (+11.9 to +27.4)** | **+20.6 (+12.6 to +28.6)** |

- In Single mode the picker did it: θ 0.5 answers calls the release's 0.9 dropped (AGN? 1,168
  → 432, wrong picks 42 → 156, partial calls 80 → 230). In the pileup the picker and the
  model share it; H0b cuts wrong picks (119 → 97) and AGN? (114 → 83).
- With or without the app's picker rule, H0b reads the same: 182.2 against 182.8 (pileup),
  123.5 against 123.4 (single).

### A human operator in the demo (2026-12-18)

The oracle with two limits a human has: words overlapped in time within HZ and DB of
another caller are lost (`DISTILLCW_ORACLE_MASK=HZ,DB`), and each word reaches the operator
S after it ends, who also waits S before taking the calls as over (`DISTILLCW_ORACLE_DELAY=S
DISTILLCW_ORACLE_LATENCY=S`; both 0.3 s by default; with the delay alone the operator sends
AGN? before the call arrives). App's picker, 10 callers, seeds 0-29, 0 busted:

| Pileup, QSO/h | S 0.3 | 0.6 | 1.0 |
|---|---|---|---|
| No mask | 277.4 | 266.8 | 250.4 |
| 10 Hz, 3 dB | 270.0 | 259.2 | 243.6 |
| 40 Hz, 6 dB | 226.2 | 217.2 | 208.8 |

- Telling overlapped callers apart matters more than reacting fast: a 40 Hz mask costs 44,
  1.0 s of delay 17-26. Single mode (3 callers, seeds 0-59) gives 127-141 whatever the
  limits: two new callers a minute set its rate.
- On the air, published CW rates are lower than any of these: the best hour of a
  DXpedition's CW operator 158-203 (an hour's average around 140, a whole DXpedition 53 over
  2,580 operator hours); contests' best 60 minutes 330-370, but at 35-40 wpm, with callers who
  send their call once. This human model lacks miscopies of weak or fast calls, fatigue and
  unruly callers, so it is an upper bound. The app (182.2) is below it in the demo and within
  a good DXpedition operator's best hours.
- **Character by character (`DISTILLCW_HUMAN="T,SEP,CAP,MISS"`).** Each character is copied
  with probability 1/(1+exp(−(L−T′)/1.5)), L its SNR (2500 Hz) with the fading over it, T′ = T
  + 10·log10(wpm/20); lost when another caller keys over a quarter of it or more within SEP Hz
  and no more than CAP dB under it; read as a letter one element off with probability
  MISS·(1−p). A word keeps what came before a lost character as a partial call (`JA1?`). With
  every limit off it gives the oracle's output exactly; `DISTILLCW_HUMAN_TRACE` prints each
  character. Base: T −15 dB, 40 Hz and 6 dB, MISS 0.3, delay and latency 0.6 s; one
  assumption moved at a time (busted QSOs over both modes in brackets):

  | | Pileup (10, seeds 0-29) | Single (3, seeds 0-59) |
  |---|---|---|
  | **Base** | **196.8** | **130.9** (1) |
  | T −18 / −12 dB | 205.2 / 189.0 | 131.7 / 118.4 (3 / 0) |
  | Overlap 20 Hz, 3 dB / 80 Hz, 10 dB | 229.8 / 166.8 | 136.5 / 101.9 (6 / 1) |
  | MISS 0 / 0.6 | 199.4 / 194.0 | 133.7 / 127.3 (0 / 6) |
  | Delay 0.3 / 1.0 s | 206.0 / 192.4 | 130.3 / 125.3 (0 / 1) |
  | All optimistic / all pessimistic | 246.4 / 150.6 | 135.9 / 85.4 (0 / 5) |
  | The app (H0b) | 182.2 | 123.5 (0) |

  The base lands at the top of the DXpeditions' best hours (158-203). Telling overlapped
  callers apart sets the range (167-230): 70% of the demo's callers are within ±30 Hz of
  zero beat. The app reaches 93% of the base human in the pileup and 94% in single mode, with
  no busted QSO. How close two calls can be and still be told apart is an assumption, not a
  measurement.

### Our receiver muted while we send (2026-12-19)

Until now the demo heard the band while we sent, which only a remote receiver does. On the
user's IC-705 over its network audio (measured 2026-12-19) the audio is digital zero while it
sends, with no sidetone, and comes back 0.48 s after the last element (semi break-in 0.5 s),
in 20-30 ms; AGC FAST under a strong station pulls the passband floor down 32 dB at most. The
demo now does the same: an IF filter, the audio stage's hiss, the receiver muted from our first
element to the break-in delay after the last (`DISTILLCW_BREAK_IN`, default 0.5 s). The oracle
and the human model lose a word that overlaps the mute too. Same seeds and settings as above
(the app's picker), busted QSOs in brackets:

| QSO/h | Pileup, 0.2 s | 0.5 s | Single, 0.2 s | 0.5 s |
|---|---|---|---|---|
| Ideal (oracle) | 277.4 | 255.4 | 134.1 | 131.8 |
| Human (base) | 196.8 (1) | 179.8 (1) | 130.9 | 124.0 (3) |
| **H0b, the app** | **174.8** | **148.8 (7)** | **121.2** | **109.0 (6)** |
| Release (row a above) | 165.0 | 137.8 (2) | 100.9 (2) | 89.2 (11) |

- **0.2 s costs almost nothing.** Callers start 0.3-1.5 s after we stop, so the oracle and the
  human lose nothing and the app 7 (182 → 175 in the pileup, 124 → 121 in Single).
- **0.5 s costs a sixth and brings busts.** A caller starting within the half second loses
  his first dot or two, and what is left is another letter, read as surely as any: JJ5WB as
  OJ5WB, W3OWX as M3OWX, VK8M as UK8M, AA8XW as TA8XW, SM3RI/P as IM3RI/P. We send that; his
  correction starts as early and is clipped the same way, and its copy matches what we sent.
  The human model busts the same way.
- **Marking such words did not pay.** A word whose channel was keyed in the first 0.1 s after
  the mute had its first character made "?" (not a call, so not sent, nor taken as our call
  sent back): at 0.5 s busts 7 → 4 and 6 → 4, but 148.8 → 115.6 and 109.0 → 95.1, as every
  answer that starts early sends us round again. Taking "?" plus the rest of our call as our
  call sent back let a wrong call through (AA2QU logged for UA2QU). Dropped: shorten the
  break-in delay instead (the app's guide says so).
- **The defaults since: callers from 0.4 s, break-in 0.3 s.** The demo's earliest callers
  were too early: on the IC-705 recordings (a POTA pileup and a QSO, 42 overs) none started
  sooner than 0.42 s after the other stopped (median about 0.9 and 1.2 s), where the demo had
  15% of calls start within 0.4 s. Callers and replies now start from 0.4 s, and the demo's
  break-in is the user's new setting, 0.3 s. Same seeds: ideal 274.0 / 137.2, human 197.0 /
  129.0, H0b 176.2 / 122.6 (1 busted in Single), release 158.2 / 97.3 (pileup / Single). These
  are README's table.
- **0.2.0's engine under the same conditions**: the demo of this version with 0.2.0's
  `engine.rs` and `decoder.rs` (no TX detection, no noise fill, the decoder hears the muted
  receiver's silence as it is) works 132.6 ± 3.5 QSOs an hour in the pileup (4 busted) and
  86.3 ± 2.6 in Single (2 busted), against 0.3.0's 176.2 and 122.6: on a muted receiver
  0.3.0 works 33% and 42% more.

## The detector behind a narrow radio filter (2026-12-20)

The detector takes the median of the Band's 10 Hz bins for the noise floor. Behind a 500 Hz
CW filter most of the default Band (300-1500 Hz) holds only the audio stage's hiss, so the
floor sits under the passband's noise and the noise itself opens channels. Measured filter
skirts (Sherwood, −6 / −60 dB): IC-7300 515 / 666 Hz, IC-7610 517 / 658, FTdx5000D 530 / 715,
FT-1000D 420 / 810; 455 kHz crystal filters 500 / 1500-2000 (YK-88C, YF-122C, makers' figures).
DSP filters are 60 dB down 70-95 Hz past the −6 dB point; crystal skirts are slower but take
signal and noise down alike. So the detector looks inside the −6 dB points only:
`engine::filter_band` (app: ⚙ Radio filter; `distillcw-cli --filter PITCH WIDTH`) puts the
Band a tenth of the width (at least 25 Hz) inside each edge and Channels at most at the band's
width over the channel filter's, plus one (at most 12): 500 Hz at 700 Hz gives 500-900 Hz and
9 channels. Both modes use the same detector, so the setting serves the skimmer and Single.

Synthetic 60 s files (band noise through the filter's response, the audio stage's hiss 60 dB
down; stations at 0 dB keying `CQ TEST JA1ABC`), H0b, `distillcw-cli`, skimmer:

| 500 Hz at 700 Hz | Noise only: false words, default Band → Radio filter | Stations at 530, 700, 880 Hz: lines besides the three stations' copies |
|---|---|---|
| DSP (IC-7300's skirt) | 3 → 0 | 9 → 0 |
| Crystal, 6/60 shape 1.9 | 1 → 0 | 11 → 0 |
| Crystal, 3 | 3 → 0 | 10 → 0 |
| Crystal, 4 | 5 → 0 | 10 → 0 |

- With the Radio filter each station is read whole on one channel at its pitch. With the
  default Band behind the DSP filter the 880 Hz station was read only in part (`CQ TEST
  JA1ABC JA1A5`, on a channel at 831 Hz); the other lines are noise and doubled channels.
- With a 250 Hz filter (stations at 700 and 790 Hz) the default Band gave 8 (DSP) and 15
  (crystal 3) such lines, the Radio filter (600-800 Hz, 5 channels) none.
- Single, listening (`--single-auto`): no false words with either Band; with the Radio filter
  it locks when the first station keys (4.0 s) instead of on a noise peak at 1.0 s.
- Model steps follow the channels open: the CLI's time for a file fell 4-180 times (on this
  Mac ONNX Runtime runs the model through CoreML, so the times are for comparison only).

## The DXpedition demos on a band like the contest's (2026-12-21)

The contest's band (below) on the pileup and single demos too (`demo::Band`, on by default;
`DISTILLCW_BAND=off` gives the demo before it, exactly; or `steps=0|1,qrn=PER_S,flutter=SHARE`):
the noise steps ±6 dB every 10-60 s, a static crash a second (2-30 ms, 3-20 times the noise),
and 10% of the callers flutter (Doppler 5-15 Hz) in place of their slow fading. These are
drawn apart from the callers, so the same seed gives the same callers, levels and timing.
The human model now copies each character against the noise as it is then, and a fluttery
signal needs 6 dB more (`DISTILLCW_HUMAN`'s fifth value; default 6). Hypothesis: the band
costs the human more than the app, which hears every caller's level as the band moves.

10 minutes, paired by seed, QSO/h (busted):

| | Pileup (10, seeds 0-29) | Single (3, seeds 0-59) |
|---|---|---|
| Ideal (oracle) | 274.0 | 137.2 |
| Human T −15, quiet band (as before) | 195.4 | 127.4 |
| Human T −15 | 191.2 (3) | 122.8 (1) |
| Human T −12 | 187.6 | 114.1 (1) |
| Human T −9 | 175.6 | 101.1 (4) |
| The app (H0b), quiet band | 176.2 | 121.8 (1) |
| **The app (H0b)** | **174.6** | **119.9** (2) |

- The band costs the human 4 QSO/h in either demo and the app 2: within the noise for both
  (app, band on − off: −1.6, 95% −8.4 to +5.2; −1.9, −8.0 to +4.2).
- In the pileup the app is 17 under the base human (−26 to −8) and level with T −9. In single
  mode it is level with the base human (−3, −10 to +4) and above T −12 (+6, −2 to +14).
- With the human 3-6 dB less sensitive, as the published copy thresholds suggest (see the
  contest below), the app equals the human in the pileup and is ahead in single mode.
- The app's run (`distillcw-cli --features tiny --model models/s3/h0/h0.dcwt`) gives the
  same output as ORT and runs in parallel; ORT through CoreML on a Mac does not (parallel
  runs hang or print nothing).

## A contest run: the ARRL DX CW from Japan (2026-12-21)

`distillcw-cli --demo MIN --contest [--rate PER_MIN]` (app: Demo → Contest; assumptions in
`core/src/contest.rs`, changed with `DISTILLCW_CONTEST="k=v,..."`). We call `CQ TEST JL1NIE`
and send `5NN 100`; W/VE stations call and send `5NN` and their state. Hypothesis: with
three callers at most, the app's copy is as good as a human's but it loses time on the
exchange, where a word of two letters is easy to get wrong.

- **The stations.** Strength and speed follow the Reverse Beacon Network: JA skimmers
  hearing W/VE on 2026-02-21/22 (the ARRL DX CW), SNR 5/9/16/24/31 dB at the 10/25/50/75/90th
  percentile, 25/29/33 wpm at the 10/50/90th. The RBN measures in 50 Hz against noise in
  500 Hz and hears the strong runners best, so the demo moves it down 6 dB and converts it to
  2500 Hz (−7 dB): a median of +3 dB. 20% of east coast stations flutter (auroral path, 5-15
  Hz Doppler). A station leaves 20-180 s after it arrives unless we are working it.
- **The band.** The noise steps ±6 dB every 10-60 s; static crashes of 2-30 ms at 3-20 times
  the noise, one a second (both `demo::Band`, every demo's since); another JA running 120-230
  Hz away at 8-25 dB 15% of the time.
- **The exchange.** Replies vary as on the air (`TU 5NN MA`, `R 5NN MA`, `5NN MA MA`, `599
  MA`, …). The app takes a state with a report (`5NN`, or a garbled one such as `F5NN`), or
  the same state twice; else it sends `ST?` (twice at most, then `AGN?`). A QSO counts when
  the call and the state are both right.
- **The human.** The base human of the DXpedition demo (T −15 dB at 20 wpm, 40 Hz and 6 dB,
  MISS 0.3, 0.6 s). New: each character is judged against the band noise as it is then, and
  a fluttery signal costs a fifth value of dB (`DISTILLCW_HUMAN="T,SEP,CAP,MISS,FLUTTER"`;
  0 by default, so the other demos are unchanged). Static crashes do not touch the human
  model.

20 minutes, seeds 0-9, paired by seed, valid QSO/h (busted, wrong state in the log):

| | 2 callers a minute | 1 a minute |
|---|---|---|
| Ideal (oracle) | 112.2 | 63.9 |
| Human T −15, flutter 0 | 90.3 (1, 1) | 52.2 |
| Human T −15, flutter 6 dB | 92.4 (1, 1) | 53.7 |
| Human T −12 | 88.8 (1, 0) | 46.8 (2, 1) |
| Human T −9 | 78.0 (0, 1) | 43.8 |
| **The app (H0b)** | **82.5** (4, 5) | **48.6** (1, 1) |

- At 2 a minute the app is 10 QSO/h under the base human (95% interval −22 to +2) and at the
  level of a human 3-6 dB less sensitive (T −12 to −9). At 1 a minute it is within 5 of every
  human. Ideal copy still takes 20-30% more: the band's weak and fast callers set the rate,
  not the operator.
- The human's base is likely too kind here. On the air a CW signal "just decodable" by ear
  is put at −10 to −12 dB in 2500 Hz (−14 for a better operator) ([PA2OHH](https://qsl.net/pa2ohh/24nerd.htm));
  a listening test needed +8 to +12 dB in narrowband noise for every sign right at 80-150
  signs a minute ([Scand. Audiology, 1995](https://informahealthcare.com/doi/abs/10.3109/01050399509042211)).
  T −15 at 20 wpm is −13.4 at 29 wpm, the contest's median. Fatigue over 48 hours and
  static crashes are not in the model. With T −12 to −9 the app is level with the human.
- Flutter at 6 dB makes no difference within the spread of 10 seeds.
- Where the app loses against the human is the exchange: at 2 a minute 5 of its 280 QSOs
  logged a wrong state (`ND`, `NS`, `NE`, `TN`, `MB`: each a real abbreviation), against 1
  for the base human. `DE` before a call is not taken as Delaware. Its 4 busted calls are a
  letter added or one element off, as in the other demos.

### The state checked against the call area (2026-12-21)

We now send our power in cut numbers (`5NN ATT`) and, when we give our call, `TU JL1NIE
TEST`. The states are the ARRL DX rules' multipliers (v2.0, 2024-01-04, 5.2.3): the 48
contiguous states, DC, and the Canadian provinces and territories plus Labrador (LB, VO2,
counted apart from NL, VO1); Alaska and Hawaii count as DXCC entities. A state is taken only
when it is in that list and either fits the call's area (`contest::fits_call`: W1 → New
England, W3 → PA, DE, MD, DC, VE1 → NS or NB, VO2 → LB, …) with the report or after `ST?`,
or comes twice (a station living outside its area: a tenth of them here). Else `ST?`, three
times at most; then the state copied most often is logged. A state word is no longer read as
a fragment of the call (before, `CA CA CA` after `ST?` made the operator send the call
again). Hypothesis: the wrong states go, for a few more `ST?`.

2 a minute, 20 minutes; before: seeds 0-9 as above; checked: seeds 0-29 (busted, wrong
state):

| | Before (10 seeds) | Checked (30 seeds) |
|---|---|---|
| Ideal (oracle) | 112.2 | 113.5 |
| Human T −15 | 92.4 (1, 1) | 96.4 (4, 0) |
| Human T −12 | 88.8 (1, 0) | 93.2 (6, 0) |
| Human T −9 | 78.0 (0, 1) | 80.4 (2, 1) |
| **The app (H0b)** | **82.5** (4, 5) | **85.0** (4, 2) |

- The app's wrong states 5 in 10 seeds → 2 in 30, with 177 `ST?` in 600 minutes. The two
  left fit the check: `MT` from a 7 (MT is a 7 state) and `MS` heard twice from a 0.
- The app is 11 under the base human (95% −18 to −4), 8 under T −12 and level with T −9.
  Ten seeds are too few for this: with the same rules they gave the app +2 against the base
  human before the list changed, and −12 after (the callers drawn differently).
- What the app loses is the exchange, not the call: 448 `AGN?` against the human's 559, but
  177 `ST?` against 137 and 119 wrong picks against 24.

### Why the app miscopies and asks again (2026-12-21)

The 121 wrong picks of those runs (`DISTILLCW_PICKTRACE`), against the caller's call: one
letter wrong 49, other errors 47, the end of the call cut off 14 (picked 0.3-0.7 s before
the station stopped), the first letter lost 11. Median confidence 68-81%, so most were
guesses; 67 of them (55%) were no W/VE call at all (`R3PDP`, `5A4M`, `JN2XYJ`), and a few
were the other JA runner's `CQ TEST 7K5EU`. Of the 176 `ST?`, about a third followed a
clean state from a station outside its call area (`5NN NY` from a W4), which the rule above
asks twice; the rest a state garbled or lost.

Changes: in the contest the picker answers only calls that can be calling us
(`Picker::valid` = `contest::is_wve`); a state copied 90% sure or more with a clean `5NN`
is taken even outside the call area (`STATE_SURE`, `DISTILLCW_STATE_SURE`). 30 seeds, 2 a
minute (busted, wrong state; `ST?`, `AGN?`, wrong picks):

| | Before | After |
|---|---|---|
| Ideal (oracle) | 113.5 | 108.3 |
| Human T −15 | 96.4 (4, 0; 137, 559, 24) | 95.7 (1, 2; 67, 543, 17) |
| Human T −12 | 93.2 | 90.4 |
| **The app (H0b)** | **85.0** (4, 2; 177, 448, 119) | **86.7** (4, 5; 108, 379, 81) |
| App, no sure state | | 83.8 (5, 5; 158, 415, 85) |
| App, picker θ 0.7 / 0.85 (0.5) | | 80.6 / 80.7 (`AGN?` 580 / 914; wrong picks 62 / 33) |
| App, `DISTILLCW_WAIT_OPEN=1` | | 86.5 |

- Wrong picks fall a third and `ST?` 40%, but the app gains only 2 and stays 9 under the
  base human (95% −15 to −2): the human's rules changed alike.
- Asking more instead of guessing loses: a stricter picker trades each wrong pick saved for
  about four `AGN?`. A wrong call costs the station one over to correct it; `AGN?` costs a
  whole round. Waiting for the station to stop before answering a cut-off call changes
  nothing.
- What remains is the decoder's copy of weak, fast calls (median +3 dB in 2500 Hz, 29 wpm):
  its confidence is low where the human's ear is not. That is for the model (training on
  contest speeds, static and flutter), or for a list of active calls (the contesters' super
  check partial), which the demo's operator does not use.
- Held out (seeds 100-129, not used to choose these rules): the app gains nothing (−2.2,
  95% −8.6 to +4.3) and is 18 under the base human; wrong picks 128 → 63 and `ST?` 241 → 104
  hold. Rules are chosen on seeds 0-29 and reported on seeds from 100 on since.

### A partial call answered with the call and the exchange (2026-12-21)

In the contest a station answers our partial call (`0ZK?`) with its whole call and its
exchange (`KU0ZK 5NN IA`), and answers our exchange with `TU` or `R` (user, 2026-12-21). It
takes a partial as its own when 2 characters or more of it in a row are in its call (`JN4?`
→ KN4JS; user, 2026-12-21; first tried: one character off, which gave the table below). Our
operator waits for that whole over, answers with `KU0ZK 5NN ATT`, keeps the state it heard,
and logs on `TU`, `R` or `QSL` only: anything else may be its call sent back to correct
ours. Held-out seeds 100-129, 2 a minute:

| | Before | After |
|---|---|---|
| Human T −15 | 104.7 (4 busted) | 99.5 (3) |
| **The app (H0b)** | **86.3** (7) | **87.7** (9) |

- The app: +1.4 (95% −5.7 to +8.8); the human: −5.2 (−10.3 to −0.3): waiting for the whole
  reply to a partial costs the one who used to answer at once. App − human: −11.8.
- A first version took any word after our exchange as the station's acknowledgement: +6.5
  for the app, with 13 busted QSOs instead of 7 (its call sent back, correcting a call we
  had cut short, was logged as `TU`).
- With 2 characters enough (as now): the app 89.4 (8 busted), +1.7 on one character off
  (95% −3.3 to +6.2); the human 99.1 (−0.4). App − human: −9.7 (−17.9 to −0.7).

## The whole 40 m CW band from one IQ stream (2026-12-21)

A receiver serving IQ (a SpyServer's Airspy HF+ at 912 kS/s / 8 = 114 kS/s, centred on 7.030
MHz) holds 7.000-7.060 MHz, where the RBN's JA skimmers spotted up to 71 calling stations in 10
minutes of the 2026 ARRL DX CW. `distillcw_core::wide` cuts it into sub-bands with a polyphase
filter bank (the one of mfsk-core's `iq/pfb.rs`, by the same author, relicensed MIT), 4x
oversampled: 192 sub-bands 593.75 Hz apart, each at 2375 Hz. Each sub-band goes to 3200 Hz,
through a sharp filter (flat ±650 Hz, 70 dB down from ±750) and up to 850 Hz as real audio,
the input of an unchanged `Engine` in skimmer mode: 103 of them for the 60 kHz. Each opens
channels only in its own 594 Hz, so a station is decoded once; its detector sees 350 Hz past
that (`Config::look`), so it can tell a strong neighbour's skirts and sidelobes (below) for what
they are. `distillcw-cli --iq FILE.cf32 [--iq-fs HZ] [--iq-centre HZ] [--iq-span LO HI]
[--threads N]` reads raw float32 IQ; `cargo run --example synth_iq` writes a synthetic band and
its truth.

Synthetic 60 s, 30 stations at -3 to +20 dB (in 2500 Hz) and 18-35 wpm calling CQ, every fourth
within 15 Hz of a sub-band boundary; H0b (tiny), this Mac (M5):

| | Calls copied | Copied twice | Other channels | CPU, one thread |
|---|---|---|---|---|
| Sub-bands 1187.5 Hz apart, no sidelobe rule | 30 / 30 | 0 | 30 | 0.80 core |
| 593.75 Hz apart, sidelobe rule | 30 / 30 | 0 | 1 | 0.45 core |

- Frequencies within 0.2 Hz of the truth. A carrier through the bank shows nothing within 105
  dB of it. Noise alone costs 0.12 core for the 103 Engines; each channel about 1% of a core
  (the decoder and its channel). With 8 threads the minute took 8.8 s.

### A strong station's keying sidelobes opened channels

Each strong station had channels 30-200 Hz either side copying nonsense. The cause is the
spectrum of keying, not the bank: a keyed carrier's spectrum is that of its envelope about the
carrier, and the envelope is pulses on a grid of the dit length T, so the spectrum is sinc²-like,
zero every 1/T (28 Hz at 33 wpm) with a lobe between. Each lobe is a local maximum, and a
station 40 dB over the noise in a 10 Hz bin keeps lobes over the 6 dB threshold for hundreds of
Hz. The old rule (skirts of a 15 dB stronger peak within 60 Hz) reaches only the first lobe or
two, and not even the first one always (13.5 dB down for a rectangular pulse): 5-10 dB stations
had a second channel 31 Hz up. A channel on a lobe copies the station's clicks. The same file
as plain audio gave the same channels, so it holds for a sound card too.

The envelope is real, so its spectrum is symmetric about the carrier. A peak at least 10 dB
under a stronger one within 300 Hz, and no more than 3 dB over the spectrum as far on the other
side, is now taken for its sidelobe (`SIDEBAND_SYM_DB`; `DISTILLCW_SIDEBAND=off` for the old
behaviour). A station there stands above its mirror; one under it cannot be told from the lobe
by its spectrum anyway. If the mirror is out of sight (past the Band, or `look`) the peak stays.
Beside 19-30 dB stations the lobes on the two sides matched within 0.2 dB; stations of their
own 100-250 Hz away (-2 to +6 dB) stood 9-10 dB over their mirror, and all were still copied.
Two earlier tries were dropped: the candidate's level at the strong station's edges against
between them separated the two only after seconds, since a 50 ms window holds an edge of a 33
wpm station almost always.

The demos, rule on against off (seeds 100-129): pileup 169.8 / 170.2 QSO/h (-0.4, -7.7 to
+6.9), single 121.2 / 120.8 (27 of 30 seeds the same), contest 85.9 / 86.8 valid QSO/h (28
the same); busts 1/0, 1/0 and 9/9. No station there is strong enough over its neighbours for
the rule to matter much.

Other synthetic bands (seeds 2-5, 30, 30, 30 and 60 stations): other channels 18, 20, 26, 27
without the rule, 0, 1, 1, 0 with it; the calls missed (one in three of them) were the same
either way, each a station within 7-18 Hz of a stronger one.

The few left are lobes just over the threshold. A 12 dB station's lobe 95 Hz off was 2 dB over
the noise on the minute's average and the same on both sides, but in one 1.5 s look it read 4
dB over its mirror: there a bin's estimate is |S + n|², whose cross term 2 Re(S n*) is no more
symmetric than the noise, and over 15 segments it spreads by sqrt(N² + 2SN) / (sqrt(15) (S + N)),
about 1 dB where S = N; of the 4300 peaks judged in that minute some differ by three of those.
A tolerance following that spread (4 of them, about 5 dB near the noise) left no other channel
on any of the five bands, but cost the contest demo 2.6 valid QSO/h (-5.1 to -0.1; four seeds
lost 12-27, one with 15 CQs unanswered while callers were there): a caller is weak too (median
+3 dB), and near a strong signal it read as a lobe. Near the noise one 1.5 s look cannot tell
a weak station from a lobe, and a longer look comes too late for a caller who sends for 2-3 s;
a missed caller costs a QSO, a lobe's channel only some nonsense the picker passes over, so the
tolerance stays 3 dB. Opening such a peak at once and closing it when a longer look finds its
mirror would remove those too.

## Strong stations taken for our own transmission (2026-12-21)

A station of +20 dB or more, sent through the app as plain audio, came out garbled (`CQ UEST
2HAY 1H6OAY` for `CQ TEST JH6OAY JH6OAY` at +30 dB), in both modes, and worse the stronger it
was; at +10 dB it was right. The model was not the cause: the decoder fed the same audio
directly read it perfectly up to +60 dB and with no noise at all, and so did the channel filter
(`Steer`) before it, at 50 to 400 Hz. The cause was `Engine::band_floor`, the detector of our
own transmission. It finds the receiver's passband from the receive spectrum's noise, each bin's
lower quartile over the last 10 s. A station keying more than a quarter of the time has its own
level there, so a strong one was the "loudest noise" and the passband only its own bins (at +50
dB its skirt, ±90 Hz). The floor of that "passband" then fell 40 dB at every gap of its keying,
which reads as our receiver going quiet, and noise shaped like the receive spectrum, the
station's carrier included, was filled in over the station.

Each bin's noise is now its 5th percentile (`noise_of`): every CW station pauses between words
(a word gap holds a whole 0.1 s step at 40 wpm), so at a twentieth a bin is down to the noise
however strong the station on it. The noise filled in while we send is shaped the same way, so
it no longer carries the stations' carriers, and the passband is taken after a 100 Hz running
median, so a carrier that never stops does not stand for it either. The wideband receiver's
Engines do not look for our transmission at all (`Config::tx_detect = false`): an SDR never goes
quiet for it.

- One station calling CQ, 0 to +60 dB: right at every level in both modes (from +20 dB wrong
  before). `tests/single_tx.rs` has it at +30 and +50 dB (it fails before the change).
- Synthetic 40 m IQ, five bands: stations of +15 dB and more copied 4.4-5.8 whole messages each
  in a minute, against 3.3-4.7 (measured with the smoothing alone); weaker ones the same.
- The demos, where our transmission does mute the receiver (seeds 100-129, after against
  before): pileup +5.0 QSO/h (-1.0 to +11.0), single -2.2 (-9.7 to +5.3), contest +1.1 valid
  QSO/h (-4.9 to +7.1); busts 0/1, 1/0 and 7/9. The existing tests of the detection (muted,
  sidetone, AGC) pass.

## A contest skimmer for the whole band (2026-12-21)

`distillcw-skim` (`apps/distillcw/skim`, apart from the QSO app) takes the 40 m band from a
SpyServer (`--spyserver HOST:PORT`; it picks the lowest rate reaching the span, 114 kS/s on an
Airspy HF+, and reconnects by itself) or from an IQ file (`--iq`), runs it through the wideband
receiver above, and reads every channel's text for callsigns. A call is spotted once it has been
copied the same twice on a channel within 2 minutes (a bust seldom comes out the same twice, and
a runner repeats his CQ within seconds), marked `CQ` when `CQ` or `TEST` stands around it, and not
again within 500 Hz for 10 minutes, as RBN does. The spots go to stdout and, in the DX cluster's
format (`DX de JL1NIE-#:   7012.3  JA1ABC       CW  25 dB  CQ    1234Z`), to every logger
connected over telnet (port 7300, as CW Skimmer Server): N1MM+, zLog and CTESTWIN read that. The
SpyServer client (`spyserver.rs`) and the stand-in server (`fake.rs`) come from mfsk-core, by the
same author, relicensed MIT for DistillCW.

On the five synthetic bands of the section above (30-60 stations calling CQ): 174 of 179
stations spotted, 1 bust (a +5 dB station 63 Hz from a +19 dB one, read wrong the same way
twice); the five missed were each within 18-20 Hz of a stronger one. Two kinds of false spot
were removed on the way: a word run into the call by a short gap (`JH2OXCQ`, split off now),
and one copy with `CQ` around it taken at once (four busts of one weak station in a minute; two
copies are needed now).

### A synthetic ALL JA band

`skim/src/scene.rs` makes the 40 m band of the ALL JA contest from RBN's spots of 2026 (JA
skimmers spotting JA stations on 40 m CW, 12:00 to 12:00 UTC, 41 725 spots) and JARL's 2025
results: 80 runners at once (RBN: 59 at the median, 90 at most), each for an exponential 20
minutes on average and then replaced elsewhere; placed by RBN's count per kHz (nearly all in
7.010-7.040 MHz, a tenth of that below) and kept apart as operators do (the nearest a few hundred
Hz away); SNR by the busiest skimmer's deciles less 7 dB (median +22 dB in 2500 Hz, +55 dB at
most); speed median 25 wpm with the demo's keying (jitter, weighted dahs, ramps). A runner calls
`CQ TEST JA1ABC JA1ABC TEST`, `CQ TEST JA1ABC TEST` or `TEST JA1ABC`; 3 CQs in 10 are answered
(about 65 QSOs an hour a runner; JARL's top 7 MHz CW entry made 822 in 24 h), sometimes by two
callers near his frequency; the QSO goes `JH1XYZ` / `JH1XYZ 5NN 10H` / `R 5NN 25M` / `TU`, the
number matching the call area. `examples/allja_iq` writes it with a truth file (40 times real
time); `distillcw-fake-spyserver` serves it live.

Since 2026-12-23 the default is the peak hour: that band looked too empty to the user. 120 runners
(those RBN's skimmers did not spot with them), 6 CQs in 10 answered, by 1-4 callers: 356 callers a
minute instead of 111, the nearest runner 218 Hz away at the median, 5% within 100 Hz. The
numbers are a judgement, not RBN's; `--runners 80 --answer 0.3` is close to the band the figures
below were measured on. On the busy one (seeds 2-4, five minutes each, int8): 387 of 400 runners on
60 s or more spotted, 1522 of 5249 callers, 18 busts in 1944 spots, up to about 300 channels open,
4.2 times real time on 3 threads of this Mac.

Five minutes (521 callers), H0b (tiny), this Mac (M5), 9 threads: 175-184 channels open, 1.75
times real time (about 2.4 cores).

| | |
|---|---|
| Runners on for a minute or more, spotted | 89 / 89 (all SNR bands: <10 dB 7/7, 10-20 30/30, 20-30 40/40, 30+ 12/12) |
| Callers spotted | 279 of 521 (a caller sending his call once is not spotted) |
| Spots | 376: 372 right, 4 busts, none on a wrong frequency |

With CQs answered 5 times in 10 (731 callers), 91 of 91 runners were spotted and 15 of 453
spots were busts, most of them an exchange run into the report (`21P5NN`): no prefix begins with
two digits, so such a word is not a call now. The four left: two calls cut short (`JM3A`,
`JL0ZA`), one missing its first letter (`L6AA`), and `CQT1AKL`, a `TEST` broken and run into the
call. Live, the stand-in server feeding the skimmer kept real time (85-91 channels open in the
first half minute) and the spots reached a telnet client.

### The SNR in a spot

The first spots' SNR was the channel's strongest 0.1 s step over its lower fifth: against the
scene's truth it read 23.5 dB high under +10 dB and 3.8 dB low over +30 dB. The lower steps hold
the noise in about 10 Hz (and only its lower fifth) for a weak station, and the edges of its own
keying for a strong one. Taking the noise from the sub-band detector's floor (the median of its
10 Hz bins) and the signal from the strongest step left strong stations 5-8 dB low: a step's
power was its coherent mean, which a carrier a few Hz off loses (5 Hz costs 4 dB in 0.1 s), and
a strong station's keying sidelobes raise its own sub-band's median (on a sparse band the same
reading was within 1.4 dB). Now the signal is the channel filter's incoherent power
(`Steer::power`, mean |y|²) at its strongest step of the last 10 s less the noise's share, and
the noise the lower fifth of the 103 sub-bands' floors (an SDR's noise is flat across the band);
both are turned into SNR in 2500 Hz. Reported less true, median (10-90 %), runners:

| True SNR | Before | Now, 1.5 min recording | Now, live |
|---|---|---|---|
| < 10 dB | +23.5 | +0.8 (one station +22) | +1.1 (-0.8 to +4.9) |
| 10-20 dB | +15.1 | +0.1 (-0.8 to +0.6) | +0.5 (-0.2 to +0.7) |
| 20-30 dB | +2.7 | -0.1 (-0.8 to +0.4) | +0.1 (-0.7 to +0.7) |
| 30+ dB | -3.8 | +0.3 (-0.4 to +0.5) | +0.3 (-0.3 to +0.4) |

A caller is on the runner's channel, so at first his spot carried the runner's SNR (+15 dB too
high under +10 dB, the runner's level). Each spot's SNR is now taken over the steps while the
call was sent, from the decoder's character times (`CharEvent`, `call_snr_db`): from the output
of the character before it (a character is output at its end, and a slow `J` lasts over a
second) to its own last one. Of the call's last two copies the earlier is taken: a caller's call
is copied first from him and then from the runner answering (`JH1XYZ 5NN 10H`), a runner's every
copy is his own. On the same 1.5 minutes, reported less true, median (10-90 %), callers: under
+10 dB +0.5 (-1.9 to +10.2; before +15.0), 10-20 dB +0.2 (-0.6 to +0.9), 20-30 dB -0.6 (-5.8
to +0.5), 30+ dB -0.2 (-2.2 to +0.4); runners as before (medians within 0.2 dB). The tails are
stations in a fade while they sent (a caller sends a second or two; the truth is the unfaded
level) and callers sending together.

### Speed: SIMD lanes, then the model in int8

A profile of the skimmer (one thread, the 1.5 minutes above) put 88% of its time in the model
(distillcw-tiny in float32), 81% in `ops::linear`, whose dot product kept four scalar sums that
the compiler may not reorder into SIMD lanes. With no device product installed (a PC, the
browser) `linear` now takes four frames at a time in eight lanes and the other products eight
lanes; the decoder's noise level, a sort of 6 s of frames every chunk, is a selection
(`select_nth_unstable`, the same value). 110 s became 43.7 s on one thread, 56.4 s 22.7 s on
four, with the same 141 spots. (A tile of four outputs by four frames was not vectorised and ran
2x slower. Batching every channel into one ONNX Runtime call would save under a fifth of a model
step, a tenth of a millisecond on this Mac, and was not done; ONNX Runtime was slow here for
another reason: its one session sits behind a lock, so the channels' steps ran one at a time.
Skipping chunks with no signal would save little: 2% of a busy band's chunks have nothing over 3
in the decoder's input, and a channel nobody sends on is closed.)

The skimmer then runs the model in int8 by default (`--float` for float32), as the CoreS3 does:
every weight and the attention (`Quant::All`, `quantize_attention`). On synthetic CW H0b copies
the same text in int8 from 30 to 0 dB and errs alike below (0.44%, 5.8% and 27% at -6, -10 and
-12 dB in both). Three five-minute ALL JA bands (seeds 2-4), H0b:

| | float32 | int8 |
|---|---|---|
| Runners on 60 s or more, spotted | 258 of 260 | 258 of 260 |
| Callers spotted | 790 of 1612 | 790 of 1612 |
| Busted calls | 17 of 1079 spots | 16 of 1078 spots |
| Time, 9 threads | 62-75 s | 31-34 s |

Twice as fast for the same copy: the five minutes take 31-34 s on 9 threads (9 times real time),
the 1.5 minutes 12 s on 4 threads (7.5 times). In int8 a third of the time is the int8 products
(plain Rust, not yet SIMD), 14% the channel filters.

### The contest's peak: 90 runners

RBN saw 59 runners at once on 40 m CW at the median of the 2026 contest, 76 at the 90th
percentile and 90 at most; the scene's default was 80. With 90 (`allja_iq OUT 5 SEED 90`, the
same seeds 2-4), int8, five minutes each:

| | 80 runners | 90 runners |
|---|---|---|
| Runners on 60 s or more, spotted | 258 of 260 | 293 of 295 |
| Callers spotted | 790 of 1612 (49%) | 820 of 1737 (47%) |
| Busted calls | 16 of 1078 spots | 13 of 1142 spots (5, 7, 1 by seed) |
| Channels open at most | 175-185 | 176-191 |
| Time, 9 threads | 31-34 s | 34-38 s |

The busts are of the kinds above: a call cut short (`JR1E`, `J1DSS`), its first letter lost
(`J0SGV`), `TEST` run into it (`TJL8YP`), another prefix (`K7VNN`, `K9JMX`). On 3 threads the
peak band ran at 4.5 times real time on this Mac (4.7 times in its busiest last minute), with the
same spots as on 9. An Intel N100 core is perhaps a third to two fifths of an M5 core, which
would leave the default 3 threads there 1.5-1.9 times real time at the peak: not measured.

On an x86-64 CPU with AVX2 (an N100 has it) the int8 products are AVX2's (`core/src/simd.rs`,
installed at run time into distillcw-tiny as the CoreS3 installs its own; the release is built
for plain x86-64): `vpmaddubsw` on |a| and b with a's sign, exact since the int8 values stay
within ±127. Under Rosetta 2 (which runs AVX2 but does not report it: `DISTILLCW_SIMD=avx2`) the
spots were the same as with the plain products on the 1.5 minutes and on a peak band
(`DISTILLCW_SIMD=off` for the plain ones). On a real x86 CPU (AMD Ryzen 7 3700X, 8 cores, under
WSL2; 2026-12-22), the same three five-minute bands (seeds 2-4, 80 runners), 9 threads:

| | plain int8 products | AVX2 |
|---|---|---|
| Time, 9 threads | 139-150 s | 63-69 s |
| CPU time | 548-572 s | 236-253 s |
| Spots | 377, 345, 361 | the same, line for line |

AVX2 makes the skimmer 2.2-2.3 times as fast there: 4.3-4.8 times real time instead of 2.0-2.2.
Without it, more than half of the CPU time had been the int8 products (a third on the Mac). This
CPU is about half as fast as the Mac here (31-34 s); one thread was not timed.

Against 0.4.0 on the same CPU and bands (9 threads; 0.4.0 built from its tag with ort's
`load-dynamic` against onnxruntime 1.32.0, as its statically linked onnxruntime needs a newer
glibc than this machine's 2.35):

| | 0.4.0 (ONNX Runtime, float32) | now, plain int8 products | now, AVX2 |
|---|---|---|---|
| Time, 9 threads | 112-114 s | 139-150 s | 62-69 s |
| CPU time | 206-209 s | 548-572 s | 236-253 s |
| Spots | 376, 344, 359 | 377, 345, 361 | the same as plain |

On x86 the skimmer is 1.7-1.8 times as fast as 0.4.0's, not the 5 times seen on the Mac: ONNX
Runtime's float products are fast here, and 0.4.0 lost mainly to its one locked session (1.8
cores busy on average, against 3.7 now). Without AVX2 (older Atoms such as the J4125 or N5105) it
would be slower than 0.4.0 (0.8 times). The spots differ by a few a band, as float32 and int8 do
(a CQ mark, a spot 0.1 kHz off, one or two on only one side).

### Speed on x86: threads, filters, SSSE3 (2026-12-22)

Profiled on the Ryzen 7 3700X ([issue #1](https://github.com/jl1nie/deepcw-distill/issues/1)),
then changed so that every result stays the same to the bit:

- **Threads.** `Wide::run` gave each thread a fixed share of the 103 sub-bands, and the busy ones
  sit together (7.010-7.040 MHz): 9 threads kept 3.7 cores busy. Each thread now takes the next
  sub-band, the costliest of the last round first. `distillcw-skim` takes half the logical CPUs
  by default and never all of them (`--threads` is held to all but one): a logger on the same PC
  stalls when every core is busy.
- **Int8 products.** A row of the weights against four input rows at once (`a` loaded and made
  |a| once, one horizontal sum for the four). New paths, chosen at run time and each checked at
  start-up against the plain products: SSSE3 with SSE4.1/4.2 (the Atoms without AVX2: J4125,
  N5105, N6005) and AVX-VNNI (`vpdpbusd`: the N100; not run here, so the check guards it).
  `DISTILLCW_SIMD=off|vnni|avx2|ssse3`.
- **SiLU** after the feed-forward layers in eight (AVX2) or four (SSE4.1) lanes, the same
  operations as distillcw-tiny's own `exp` (`set_silu`; without it, as on the CoreS3, nothing
  changes).
- **Filters.** The channel filter (`Steer`) and the sub-band filter compute eight outputs at
  once, each with its own sum in its own order (`core/src/fir.rs`).

The same three five-minute bands, 9 threads; the spots are the same line for line as before:

| | 0.4.0 | before | now, SSSE3 | now, AVX2 |
|---|---|---|---|---|
| Time | 112-114 s | 62-69 s | 32-33 s | 27.5-27.8 s |
| CPU time | 206-209 s | 236-253 s | 230-235 s | 195-197 s |

On 3 threads (an N100 has 4 cores) the 1.5 minutes went from 35.5 s to 14.8 s with AVX2, 17.1 s
with SSSE3 and 45 s with the plain products. Without AVX2 the skimmer is now 3.5 times as fast as
0.4.0 (SSSE3 forced on this CPU). Built for x86-64-v3 as a whole (AVX2 and FMA everywhere) it
ran 10% faster again with the same spots; the release stays built for plain x86-64.

The channel filter's two mixers then turned a phasor each sample instead of calling `sin` and
`cos` (restarted from the exact phase every block, so within about 1e-13), and its buffers and
the noise estimate's are kept between calls. These are not bit-exact, but the spots of the three
bands stayed the same line for line (runners 259 of 261, callers 792 of 1612, 19 busted of 1083
spots), and 9 threads took 27.0-27.4 s: 1.5% less.

Last, the other `exp`s: the attention's softmax (`set_exp`), the convolution module's GLU
(`set_sigmoid`) and the SiLU after its depthwise convolution (`set_silu` again) run over whole
slices in AVX2 or SSE4.1, with tiny's own `exp` (the same results to the bit over a million
float bit patterns; without the hooks, as on the CoreS3, the code runs as before). The three
bands, 9 threads, the same spots line for line: 25.7-26.1 s with AVX2 (CPU 179-180 s), 30.2-30.4
s with SSSE3 (217-218 s). The polyphase filter bank on the calling thread is about 1% of the
CPU, so it was left as it is.

### The apps on int8, without ONNX Runtime

The app, the command line and the web version then left ONNX Runtime too: all run H0b's `.dcwt`
in int8 (`DISTILLCW_FLOAT=1` in the app, `--float` in the CLI: float32). The core's `ort`
feature stays, off by default, for ONNX models. The app's program went from 43.7 MB to 16.6 MB
(onnxruntime is no longer linked in). The demo, 10 minutes, seeds 0-9, paired by seed:

| | float32 (the same QSOs as ONNX Runtime) | int8 |
|---|---|---|
| Pileup, 10 callers | 180.0 QSO/h (300), 0 busted, 38 corrections | 178.2 QSO/h (297), 0 busted, 43 corrections |
| Single, 3 callers | 115.2 QSO/h (192), 0 busted, 44 corrections | 117.6 QSO/h (196), 0 busted, 40 corrections |

The differences go both ways and are within what ten seeds give. The test of our own
transmission (`tests/single_tx.rs`) passes in int8; the tests against the Python reference stay
in float32.

## Search and pounce: calling a runner as his CQ ends (2026-12-21)

The model puts a character out once the next chunk has been heard (0.48 s chunks, one chunk of
look-ahead): a station's last character comes 0.5-1 s after he stops. In search and pounce,
where the first to call a runner tends to be the one he answers, that is the whole race.

**The peek** (`StreamingDecoder::peek`): once the station's carrier is off, the input frames
waiting for a chunk and the look-ahead chunk are filled from the quietest frames of the last 6 s
and run on a copy of the model's state (the decoder itself unchanged); characters it puts past
the audio heard are dropped (`heard_end_frame`). It runs once the carrier has been off 2 of
his own units (`keying`: his unit from the shorter of his on and off runs at the decoder's 15
ms frames; `keying_at` takes the carrier at the channel's pitch, not a stronger station
beside him). A fixed gate (0.1 s) does not do: at 12 wpm one unit is 0.1 s.
`core/examples/peek_latency.rs`, synthetic contest transmissions (`CQ TEST JA1ABC JA1ABC
TEST`, `TU ... TEST`, `... 5NN 13M`), 20/8/2 dB, 12-40 wpm, 120 transmissions, audio a frame at
a time:

| | as is | with the peek |
|---|---|---|
| last character out after he stops (median) | 0.77 s | 0.17 s (0.12-0.26 by speed) |
| the copy right when the gate first opens | | 120 of 120 |
| while he sends, the peek not a prefix of the final copy | | 0 of 9163 frames |

The unit estimate is rough (0.6-2x: the 80 ms STFT window blurs a fast dot), so the gate is
1.5-4 of his true units, still between the gap inside a character (1) and his last character.
Without the 1-frame runs dropped from the estimate, 7 peeks gave a partial character.

**The S&P demo** (`core/src/sp.rs`, ARRL DX from Japan, `core/examples/sp_run.rs`; revised
2026-12-22, the figures above it are the first version's): one W/VE runner at a time (RBN's
runners' levels and speeds; a CQ style each: `CQ TEST W1XX`, `TEST W1XX`, `W1XX TEST`,
`CQ W1XX TEST`; after a QSO `TU W1XX TEST`, `TU W1XX`, `TU`, `W1XX TEST`) and 0-5 other JA
stations waiting for him (more now and then), each calling with probability 0.8.

Conditions (each a choice of the user's, or set on the user's correction):
- **We arrive from a spot, anywhere in his cycle, and zero-beat him.** When our tuning ends (a
  fixed 5-10 s after the last runner), the next runner has been on the air for 5-40 s already:
  his CQs and QSOs with the others have run from then, so we may land in his QSO with another,
  in his CQ or as he listens, and nothing sent before we came is heard. His call is known (the
  spot). The operator zero-beats him by ear as usual before calling, so he is within ±10 Hz of
  our pitch, where the decoder's channel sits (a rig's CW auto-tune does the same). Our calls are
  placed relative to him, as zero-beating assumes.
- **Alone** (`sp_run ... alone`): no operator. The spot gives his frequency to 0.1 kHz, so he is
  up to 50 Hz off our pitch, and the machine finds him as an ear does: every station within 70
  Hz is decoded at once (the skimmer), and he is the one whose copy holds the spotted call (one
  letter off allowed) or a W's exchange (`5NN MA`; the JA callers send their power); that
  channel is kept with its copy, and the rig is retuned to zero-beat him (by CAT), so the IF
  filter is centred on him.
- The strong QRM (another JA station 120-230 Hz away, now and then) is placed around the
  runner, as on the band, not around our pitch.
- The human and the oracle hear him anywhere in the passband (the human model knows which
  transmission is his, but calls only once his call is heard). Not simulated: the spot's delay,
  runners that have moved, which spot to go to. (Until 2026-12-22 the runner was put on our
  pitch ±20 Hz and started his first CQ as we arrived.)
- **Everyone hears the end as a human does.** A caller who expects the word that ends the over
  (TEST after the call, the call after TEST) sends 0.1-0.3 s after its last element, ready as
  it comes; past a word gap (10 units) when nothing says the over ends. The rivals, our human
  model and the oracle (the true end, never a miss) all use this.
- **Pitches spread.** Each rival calls around a pitch of his own, ±150 Hz from the runner, ±20
  Hz each time. The runner loses a call while another within 40 Hz and not 6 dB weaker is sent
  with it; he takes the call he copies clear soonest and most of, and the stronger (weight
  exp(-(clear from - first)/0.25 s + SNR/6 dB) x (0.15 + 0.85 x the clear share)): away from the
  others the first caller wins, in a pile on one pitch the one sent on after them (late or slow)
  can.
- **Our pitch from what we heard.** Nothing is heard while we send (the receiver is muted to
  0.3 s after our last element). The human calls away (80 Hz, else as far as there is) from the
  callers he heard 0.5 s or more, each placed by ear within ±20 Hz; the machine maps the callers
  from the receiver's audio (a carrier 20 dB over the half second's median, the highest within
  15 Hz, his own pitch only while he is silent) and calls where the fewest were heard within 60
  Hz.
- **Act on what is needed.** We call only once his call is heard (TEST alone may begin `TEST
  W1XX`; TU alone after a QSO invites); send `5NN ATT` only with our call and his state read
  (one letter of our call off, 3 letters of it in a row or run into the word before: then with
  our call in front, to set it right), at once once his carrier is off; anything less waits for
  his over to have surely ended on the final copy (AGN?, or he answered another, known at once
  from another's call and 5NN); after a QSO we tune away once his TU has been heard.
- **The machine reads his carrier as an operator hears it.** `his_keying`: at 5 ms from the
  channel filter (`Steer::fine`): his pitch (within 25 Hz of the channel), his level (within
  6 dB, followed through fading) and his unit, learnt from his own copied overs (their length
  in units over the time between their first and last characters); the dah-dit estimate split a
  fluttery runner's dahs and called a second early. A word known to end the over ends it after
  1.5 units off (past the gap inside a letter: the others start 0.1-0.3 s after him, a letter's
  gap would let them in); a word's start is not taken for the word (TES is not TEST yet).

30 minutes x 6 seeds each (Ryzen 7 3700X; the first column the arrival before 2026-12-22 on
the same machine):

| | QSO/h (CQ on arrival) | QSO/h | chances | calls | won | delay (median) | answers not read | QSO/h alone |
|---|---|---|---|---|---|---|---|---|
| human (ear) | 60.0 | 61.0 | 436 | 374 | 51% | 0.61 s | 11 | |
| peek | 49.7 | **51.3** | 440 | 353 | 48% | 0.28 s | 18 | 55.3 |
| confirmed | 27.3 | 44.0 | 449 | 275 | 51% | 0.93 s | 16 | 40.3 |

Arriving mid-cycle, the peek stays 10 QSO/h behind the human, as when the CQ began on our
arrival; without the peek QSOs rise (44.0 against 27.3) as the decoder has heard him before his
first chance. The human's median delay grows to 0.61 s as more of its calls follow overs it
judged by a word gap.

Alone, the machine does as well as zero-beaten (55.3 and 40.3 against 51.3 and 44.0: within
the ±4 the paths move): the peek's found 245 of 250 runners, 7.6 s after arriving (median), 4
of them on another's channel (15 Hz or more from his: a caller's copy that looked like his
call). It had made 48.3 before two corrections: the strong QRM was placed around our pitch,
so a runner tuned 50 Hz off could have it 70 Hz away (zero-beaten never under 110 Hz); and
without retuning to zero-beat him, the callers 150 Hz on his far side sat on the IF filter's
skirt, missing from the pile map, so the machine called on top of them (its win rate fell
from 56% to 47% as he lay 0 to 50 Hz off; with the filter off it did not). Two finders on the
carrier alone did worse: the carrier keyed most within 70 Hz over 16 s (39.3 QSO/h before the
corrections: callers taken for him, weak runners missed), and that carrier tried and left when
his call or exchange was not read there in 20 s (44.0 on 30 minutes x 3). (Chances count the
overs ending while we wait in the hunt; alone, the machine also calls on the over in which it
found him, so its calls can outnumber them.) Between runs of different code the figures move by
about ±4 QSO/h (the random paths change); the same code gives the same figures.

What the trace showed on the way, each a rule the operator follows and the code had not:
the answer to our call taken as over at the word gap after our call (AGN? sent before his
state: 45 in 30 minutes x 6, now 2-5); 30% of the answers to us not read for a junk letter in
front of our call or one letter off (83 of 238 with the oracle); a 4-unit gate after the last
word, which the others' calls 0.1-0.3 s after the runner filled; calls on `TEST` alone in a new
runner's first CQ (a fifth of the machine's calls came while he was not listening). The human
model is the one that keeps no lapse of attention for 30 minutes; its perception (threshold,
40 Hz/6 dB, knowing whose over it is and when it ends) was judged close to a good operator's.

## The demos closer to a real band (2026-12-23)

A user who runs contests watched the demo and wrote back: on the band several stations run on
nearby frequencies, and in a pileup AGN? does not make the callers spread out. Both were true
of the real band and not of the demo: one other JA station ran 120-230 Hz away now and then,
and each round the callers were drawn afresh, so AGN? spread them by chance. These are things
the simulation got wrong, not the decoder; and what the operator does about them is the
picker's and the operator's rules, written by hand, not the learnt model. This section makes
the band harder and then looks for the rules a skilled operator would use, from what is
measured, not by trying rules at random. Every rule is given to the modelled human too, so that
the app's distance from the human stays the decoder's alone.

How it was measured: 10-minute runs (30 seeds for the pileup and the contest, 60 for Single,
15 for S&P), the app's picker (`--reliable-first --no-twice`). A rule is compared on the same
seeds with and without it (the paired difference and how many seeds it helps, leaves alone or
hurts): the seed-to-seed spread (which callers, how strong) cancels, and 15 seeds tell more
than 60 compared by their means.

### The new conditions

- **Callers with habits**: each caller has its own reaction to a CQ (0.6-1.7 s, the same ±0.1
  s each round) and keenness (80% call again every round, the rest 50-90%); last round's
  callers come first. AGN? no longer spreads them (`DISTILLCW_SHUFFLE=1`: as before).
- **Other runners** (contest): three JA stations run 80-400 Hz from us (none closer than 60 Hz
  to another), each with its own CQ-QSO cycle, half the time on; 70% of their CQs are answered
  by a W/VE station, half of them stations of our own pool (busy with that QSO meanwhile).
- **Dupes**: 1% of the stations worked call again 1-10 minutes later, worked as any QSO and not
  counted (an assumption: no measurement of how often it happens was at hand).

The conditions alone, before any new rule (QSO/h):

| | Oracle, before → now | Human model | App |
|---|---|---|---|
| Pileup (30 seeds) | 274.0 → 261.6 | 201.0 → 160.0 | 171.6 → 138.6 |
| Single (60) | 137.2 → 145.0 | 123.8 → 125.7 | 118.3 → 111.3 |
| Contest (30) | 183.6 → 180.8 | 151.2 → 153.0 | 115.4 → 63.4 (26 busts, were 7) |

The pileup is harder for everyone; the contest run is hard for the app alone. The human model
and the oracle heard only the stations calling us, never the other runners (they work from the
truth): they had nothing to be misled by. The decision log (`DISTILLCW_ROUNDLOG`, one JSON line
per decision: what was copied, what was on the air, whom we picked) showed why the app fell: in
379 of the 624 rounds with callers of ours none of them was copied, and in 368 of those the
single decoder had locked onto another runner or a station calling him.

### The contest: leave the stations that are not ours

A frequency window would separate them (our callers sit at a median 29 Hz from our pitch, 83%
within 100 Hz; the other runners' traffic at 235 Hz, 6% within 100 Hz): a ±80 Hz window gave
101.8 QSO/h. It was dropped: a runner knows whom he can work from what they send, not from
where they are, and a caller 150 Hz off is still his. The rule kept reads content:

- **Not ours**: while we wait for callers, a station that sends CQ or TEST, or a call that is
  no contact for us (a JA: not W/VE, 4 characters or more, 90% sure), is another runner or
  answers one: the single decoder leaves it for the next station. **63.4 → 94.8 QSO/h, 12
  busts**.
- **Their run frequencies**: a skimmer over the whole passband runs beside the single decoder,
  as a runner hears the band around him. Where it copies both a CQ/TEST and a JA call within 30
  s it remembers a run frequency for 5 minutes; a W/VE call heard within 50 Hz of it is calling
  that station, neither a call to us nor an answer in our QSO. **100.0 QSO/h, 8 busts**. It
  costs CPU: the passband decoded too, about 4.5 times the single decoder alone.

The human model then heard the other runners too (within the 500 Hz passband) and used the same
two rules: 153.0 → 141.6 QSO/h, busts 1 → 5. Now human and app differ in how they copy alone.

A rule tried and dropped: calls and states overheard in other runners' QSOs, used to take a
caller's state without `ST?`. It never acted in 30 seeds (one pair learnt in 10 minutes at
most: we transmit much of the time, and the state is the last word of an answer), and in a run
it is the wrong idea anyway: a station we heard in our own QSO that calls again is a dupe.
Overheard calls and states are an S&P tool (below).

### Search and pounce: what an operator listens for

- **His state, heard before calling**: from his exchanges with the others (`JA1XX 5NN MA`); an
  answer to us that lost it is logged with it, and one that holds another state with it when it
  was heard twice. Used 1-2 times in 15 seeds: AGN? was needed 6-7 times in 141 QSOs.
- **His call, completed from its parts**: under fading an over gives `W1A`, the next `1AW`; the
  letters heard are kept, and once all have been, a part is read as his call. The app used it
  115 times in 15 seeds, the human model once (an ear copies a call whole or not at all). No
  change in QSO/h (-0.8 ± 1.9); wrong states 5 → 3.
- **He always sends TU after a QSO** (one style each: `TU W1XX TEST`, `TU W1XX` or `TU`; the
  style `W1XX TEST`, with no TU, is gone). Then the app fell behind (-14.8 ± 5.0 against the
  human, worse on 12 of 15 seeds): `TU W1XX` ends on his call, where nothing says the over
  ends, and the app waited a word gap, while the human, who had heard him end so before, called
  at once. The app had learnt the word his overs end with but did not use it; now it does, as
  the ear does: **+2.8 ± 1.7 QSO/h** (better on 7 seeds, worse on 2).

### Search and pounce on a band

The runner used to appear on our pitch each time with the same QRM around him, and the next
runner came after a fixed 5-10 s. Now the band is simulated:

- **The band**: 60 W/VE runners from 7.000 to 7.045 MHz, 70% below 7.030 (the CW segment of the
  JA band plan, 2025; W/VE Extras from 7.000, Generals from 7.025; the ARRL DX rules set no
  contest frequencies), none closer than 300 Hz. Each runs all along with his own JA callers.
- **Our VFO**: from a spot we go to the nearest runner not in the log (the call comes with the
  spot) in 1-2 s and zero-beat him; every station moves with the VFO, so the neighbours and
  their callers change from runner to runner. The run demo's QRM stations are off: the band is
  the QRM. Stations far out of the IF filter are not computed. Tuning up the band instead (a
  worked runner passed once his call is heard) is kept for measurement (`Sp::tune`).
- We land anywhere in his cycle: of 70 arrivals, the runner's next over began a median 3.5 s
  later (0.7-7.9 s for 10-90%), within 0.5 s in 3%.

The first band had runners with nobody waiting: then only we call, and we win. With 1-5 JA
stations waiting from the start and never none (`DISTILLCW_SP_EMPTY=1`: as before):

| 15 seeds | Nobody waiting allowed | Never none | Paired change |
|---|---|---|---|
| Human model | 83.6 | 67.6 | -16.0 ± 10.6 |
| App, peek | 81.2 | 56.4 | -24.8 ± 7.7 |
| App - human | -2.4 ± 6.4 | -11.2 ± 5.6 | |

With competition for every runner the decoder's distance from the ear shows again.

Then a user saw the app move its call far from every strong runner: it counted the spectral
peaks around him while he sent too, and a strong runner's keying spreads tens of Hz either side.
It now counts only while he listens, as the callers call only then (-1.2 ± 3.4 QSO/h alone:
the gain is that the call no longer jumps away). The band got three more traits a contester
knows: each runner listens through a filter 250-500 Hz wide (one each; flat over its middle
60%, down 15 dB at its edge, deaf outside), the callers spread over ±100 Hz, we call within
±60 Hz (inside the narrowest filter's flat part), and a runner is no louder than +15 dB in
2500 Hz (the RBN draw reached about +27 dB; a JA ear on a modest antenna hears less):

| 15 seeds | Before | After |
|---|---|---|
| Human model | 67.6 | 55.2 |
| App, peek | 56.4 | 49.6 |
| Perfect decoder | 80.4 | 71.6 |
| App - human | -11.2 ± 5.6 | -5.6 ± 5.6 |

The user still saw the app move far every time, and the reason was ours: the app's pile map was
nearly always empty (the others call at once as his over ends, as we do, and our receiver is
muted while we send: the human model hears no more then), and with an empty map the app placed
its call from where the others had really called, a truth it never heard, at the far edge. Now
one rule places every call, the app's, the human model's and the perfect decoder's, as a
contester does: on his pitch unless a caller was heard within 40 Hz of it (he tells calls that
far apart), else the nearest pitch within ±60 Hz with the fewest heard within 40 Hz; the app
only from its own map, on his pitch when it is empty (-1.6 ± 3.5 QSO/h against the table above).

### The human's ear set from measurements, and the S&P demo reviewed (2026-12-23)

The user found the human model's S&P figure implausible: 95% of the perfect decoder, with no QSO
logged wrong. Two settings were changed, and the perfect decoder was not one.

**Settings decided, with their evidence** (`HUMAN_T_DB`, `HUMAN_THINK_S`, `ORACLE_THINK_S` in
`core/src/sp.rs`; the other demos take them from `DISTILLCW_HUMAN=-12,40,6,0.3
DISTILLCW_ORACLE_DELAY=0.6 DISTILLCW_ORACLE_LATENCY=0.6`):

| Setting | Was | Now | Why |
|---|---|---|---|
| Ear: half the characters copied at 20 wpm, key-down, dB in 2500 Hz | -15 | **-12** | the median operator of the ZRO tests, below |
| Fluttery signal needs | S&P 0 dB more | **6 dB** more | as in the other demos (an assumption) |
| Taking in an answer before sending | S&P 0.3 s | **0.6 s** | as in the pileup (the user's decision) |
| Overlap 40 Hz / 6 dB, misreads 0.3 | | unchanged | assumptions, no measurement found |
| Calling at the end of a CQ | 0.1-0.3 s | unchanged | he expects the word; the rivals do the same |

- **The measurement**: W2RS (Ray Soifer), [The Weak-Signal Capability of the Human
  Ear](https://www.n1bug.com/www.n1bug.net/tech/w2rs/humanear.html), AMSAT's ZRO tests of
  1985-1992: five random digits at 10 wpm, each number sent three times, 3 dB weaker each level;
  the best level of 391 operators: Z4 22, Z5 46, Z6 104, Z7 123, Z8 81, Z9 15. The median, Z7,
  is -0.6 dB key-down in 100 Hz; the best quarter copied Z8 (-3.6 dB) or weaker.
- **Converted**: 100 Hz to 2500 Hz is 10·log10(25) = 14.0 dB, so Z7 is -14.6 dB and Z8 -17.6 dB.
  20 wpm has half the energy a character: +3 dB, so -11.6 and -14.6 dB. Three sendings of which
  each gives half the digits give 88% of them, about a five-digit number right half the time, so
  the level stands for our 50% a character. -12 is the median operator, the old -15 the best
  quarter. They listened in quiet to steady signals: on a contest band an ear does no better.
- **Other sources, less direct**: PA3FWM's [table](https://www.pa3fwm.nl/technotes/tn09b.html)
  puts the ZRO test at -18 dB in 2500 Hz (level Z8, the best operators); one listener
  ([PA2OHH](https://qsl.net/pa2ohh/24nerd.htm)) at 6 wpm found -10 dB just decodable, -12 perhaps,
  -14 not; VOACAP's required SNR for CW is 19 dB-Hz now, 24 before (-15 and -10 dB in 2500 Hz).
  Montnemery et al. (Scand. Audiol. 1991, 1995) measured recognition against SNR and speed: the
  papers could not be read, so nothing is taken from them.
- **The same information and noise for both** (S&P): the runner's call and frequency come from the
  spot, for the human as for the app. The human was also told whose each transmission was and when
  it ended; now he gets only the characters his ear copies on the runner's pitch (every station
  within 25 Hz, as the decoder's channel holds them) and the carrier he hears there, and the app's
  own code judges them. What differs is the ear and the time to react.
- **Static crashes** now reach every demo's human: a character is lost when a crash is louder than
  it, in the ear's 100 Hz, for half a dit or more (an assumption). A character masked by another
  station is judged on the two stations' levels alone (the noise step had crept in). A word cut by
  our muted receiver or a lost character keeps the rest in S&P, as the decoder's copy does.

**The perfect decoder** (`oracle`) in the S&P demo knew only when to call; it read the answers
with our decoder. It now reads the truth: 76.8 → 100.0 QSO/h.

**What the review of the S&P demo found** (fixed):
- **The rivals were hardly on the air.** Each time any of the 60 runners picked a caller, every
  caller on the band about to start was silenced, so neither the app nor the human heard the
  pile. Earlier S&P figures were measured so.
- **Calls over his own over**: part of his call still being sent read as the whole; the TU of `TU
  W1XX TEST` taken for its end (his speed read too fast before it is learnt); a caller's TU taken
  for the runner's; the start of his call taken for another's. They were not counted either.
- A runner left without a QSO is not gone back to for 3 minutes; his exchange after our `AGN?`
  counts as ours; another call that shares four of our letters (JL1NAB for JL1NIE) does not.

- **The call is confirmed, not waited for whole.** It is known from the spot, so a word with most of
  its letters in order (`44CC` for NB4CC), or two of them right before TEST, is his; a TEST after
  another's call is not. And once his over has ended as his overs do, a carrier on his pitch is a
  caller's, not his. The rule is the same for the human. App +8.0 ± 4.5; most of the chances it had
  let pass (80 of 105 looked at) had his call unread.

| 15 seeds (the last column 30), 10 minutes, QSO/h | Before the review | After it | On the band below, nobody nearby | ... 1-2 nearby (the window's default) |
|---|---|---|---|---|
| App, peek | 45.2 | 61.6 | 64.4 | **56.6** |
| Human model | 58.8 | 66.0 | 72.4 | 59.8 |
| Perfect decoder | 73.2 (not perfect) | 100.0 | 102.8 | 90.8 |

App − human: -8.0 ± 4.6 (standard error) and -3.2 ± 3.6. With 1-2 nearby neither logs a wrong
state in 300 minutes, and the app calls too early 11 times in 608, he 18 in 691.
The figures vary with the seeds: over seeds 0-59 the app makes 51.7, with one wrong state.

**Wrong states** (2026-12-23; the app, 60 seeds: 11 → 1 in 600 minutes, QSO/h +1.0 ± 1.2). All 11
were read from the peek before his last letter had ended (NC of NY, TN of TX), and none fitted his
call's area, while the true state did in all 11. So a state that fits neither his call
(`contest::fits_call`) nor what was heard of him before is taken only once it stands in the
decoder's final copy, 0.4 s past its last letter; 44 of the 507 states logged right are such (a
station that has moved). Waiting for his carrier to end as well missed answers beside a busy
neighbour (28 → 44); asking `AGN?` for such a state cost QSOs (-3.5 ± 1.3, or -0.9 ± 0.8 when only
the unsure ones were asked for).

**Answers to us not read** (2026-12-23; the app, 60 seeds: 71 → 28 in 600 minutes, 46.2 → 50.7
QSO/h, +4.5 ± 1.2; on the 30 seeds not looked at while making it, +4.8 ± 1.5; the human model
-2.0 ± 1.8). What became of 34 of them:
- 13: given up 12 s after our call while he was sending. He is now waited for up to 20 s while what
  is copied looks like our call. Waiting for any carrier on his pitch gained nothing (-0.8 ± 2.0)
  and doubled the early calls (7 → 14): it was often another station's.
- About 12: our call copied with the gaps between letters wrong (`JL16E`: N I E and 6 differ in
  their gaps and one dot) and taken for another station's. Calls are now compared in dots and
  dashes too, one in eight wrong at most.
- About 5: only the end of our call left before the 5NN (`IE 5NN UT`): two letters are enough there.
- Left as they are: `5NN RI` with nothing of our call, which may be an answer to anyone.

**Calls over his over, again** (2026-12-23; app 29 in 606 → 9 in 595 (7 with the skimmer's shorter start), -1.8 ± 1.7 QSO/h; human 22 in
707 → 16 in 709). Nearly all came from a wrong idea of how his overs end:
- An over cut short was learnt as his way to end (`WY7CR` of `WY7CR TEST`), most of all the one we
  had just called over, so the next was called over too. Now only a TEST is learnt from the over we
  call on; the rest from overs known to have ended, and a shorter ending never replaces a longer.
- Noise before the TU, or the TU spoilt (`00 TU KD6GFU`, `T KD6GFU`), made an over after a QSO look
  like a CQ, which may end otherwise.
- A CQ is not over on his call alone with no TEST heard, and where his overs end in TEST we wait 14
  units after his call instead of 10; a TEST after another's call begins his next over.
- Waiting for a TU alone to be heard twice, or 14 units after every TU, cost QSOs and was dropped.

**The band made real** (2026-12-23):
- **The runners nearby are runners**: with callers of their own, spotted, workable, and hearing us
  if our call falls in their filter. Before, they sent a script and nobody called them. If one of
  them answers our call to another, we work him: the app reads the whole passband (a skimmer
  beside the single decoder), the human hears it. The skimmer runs only from our call until 12 s
  after it, started on the 4 s before, taken in at three times real time at most:
  as good as all the time (-0.2 ± 0.7 with 6 s, 30 seeds; 4 s against 6 s +0.4 ± 0.9) for half its
  cost (10.6 s of CPU for 5 minutes, 14.1 all the time, 6.9 without); worth +2.6 ± 1.7. The web
  version kept real time in a browser tab running seven times slower than this Mac's fast cores
  (load 40% at the median, over 100% for moments after a call).
- **15 JA runners** for W/VE (the number and their +8 to +25 dB are assumptions), called by W/VE
  stations: no contacts for us. Without them: +4.0 ± 3.9 for the app.
- **Of the W/VE runners heard together the strongest is called**; between frequencies, the nearest.
- **How close**: 1-2 more within ±250 Hz, 100 Hz or more from each other (the user: one or two in
  500 Hz is a crowded band; RBN's nearest is 300 Hz away at the median, 5% within 100 Hz). With
  1-4 at 70-250 Hz, 50 Hz apart, the app made 32.0 and the human 47.2: of 33 answers the app
  missed, 9 had another station within 25 Hz of him as loud or louder (1 of 84 it read), which no
  filter separates.
- **A narrower channel filter does not help.** `Config::bw` is the half width: 50 is 100 Hz between
  the -6 dB points (H0 was trained on 40-70 Hz in all). 70 Hz: 0.0 ± 3.8 with 1-4 nearby, -0.4 ± 5.1
  with none; 50 Hz: 45 fewer with none.
- **Silence**: the band's runners began up to 30 s after the start, so a strong one could stay silent
  on our pitch for half a minute; now within 6 s. A runner of whom next to nothing is copied for 15 s
  is left (both), not after 45 s.
- **JA calls as issued** (`contest::ja_call`, the bureaus' newest calls on 2026-11-02 from
  [hamlife.jp](https://www.hamlife.jp/2026/11/02/ja-callsign-fuyojyoukyou20261102/), two-letter
  ranges from [Wikipedia](https://ja.wikipedia.org/wiki/日本の呼出符号)): two-letter suffixes only
  with JA, 7K-7N only with 1-4, no prefix an area has not reached. In every demo and the ALL JA band.

### Every demo now

| 10-minute runs | App | Human model | Perfect decoder | App / human |
|---|---|---|---|---|
| Pileup (30 seeds) | 133.6 | 133.4 (1 bust) | 251.0 | 100% |
| Single (60) | 114.9 | 109.5 (4) | 140.9 | 105% |
| Contest run (60; valid QSOs: call and state right, no dupes) | 121.4 (6 busts) | 123.0 (12) | 179.3 (9) | 99% |
| S&P on the band, the app with the peek, 1-2 runners nearby (120; perfect 30) | 55.0 | 64.8 (2) | 89.4 (2) | 85% |

**The contest run answers whom its skimmer copied** (2026-12-23; 60 seeds: 99.5 → 108.1, about
+8.6 ± 3.7; +7.2 ± 5.3 on the 30 seeds not looked at before). The passband's skimmer ran beside
the single decoder already, but only told where other stations run; the callers it copied were
thrown away, while the human model hears everyone in the passband. In 100 of the 519 AGN? a strong
caller in the clear had not been copied at all, most often with the single decoder on a louder
runner (the human: 22). Now a contact's call the skimmer copied 70% sure or more, on no other
station's run frequency, is answered, and the single decoder goes to him while we send. AGN? 519 →
399. Left: about 60 calls misread by a letter or more (the human 32), each a correction.

Then a mistake of the simulation was put right (it had been there all along): when nobody had the
call we sent and a few callers went again, one could be drawn twice and sent over himself. With it
gone the app makes 106.9 over the 60 seeds (S&P has no such draw).

**Calls misread in the run** (2026-12-23; 60 seeds: wrong picks 114 → 87, 106.9 → 112.3 QSO/h, +5.4 ±
2.1; app − human -5.1 ± 3.5). Of 677 calls answered in 30 runs 83 were wrong. From the code:
- 13 had lost their end (`KX1N` of KX1NYJ), 11 of them copied 98% sure: a word's confidence is that
  of the letters copied and says nothing of one missing. While we wait for calls a word ends after
  3 dits of silence (0.2 s at least), a letter's gap. Now the decoder's peek is asked first: with a
  letter still to come the word goes on. Waiting 4 or 5 dits instead gained nothing (-1.0 ± 1.7,
  -0.6 ± 3.1). Pileup +2.2 ± 2.2, Single +1.7 ± 2.5.
- 10 were no W/VE call at all (`N99FC`, `KB1FVDG`): `contest::is_wve` looked only before the first
  digit. One digit and one to three letters now, for the calls we answer and those sent back to
  correct us; what only begins as a W/VE call is still no JA station (`wve_prefix`).
- 21 of the 55 calls less than 70% sure were wrong, and 26 of the 83 had another signal near them
  (the picker's crowd rule is off). Not changed: a stricter picker sends AGN? more often.
- Most of the rest are the decoder's own, a letter wrong (`KG8DZ` for KG8DO).

**Answers sent again** (2026-12-23; 60 seeds, 112.3 → 121.4 QSO/h, +9.1 ± 2.8; app − human -1.6 ±
3.7, the table above). Our call and number went out 1772 times for 1127 QSOs. Of the 506 times no
answer was confirmed:
- 191: the decoder was not on the station. The demo held the channel only at the moment our
  transmission ended, and a channel with no signal for 5 s (`single_release`) had been closed
  before that; the decoder then went to a louder station. Held while we send, 17 are left
  (this alone +3.7 ± 2.4; `core/tests/demo_single.rs`). Listening to a radio (`single_switch`) the
  engine sees our transmission and holds the channel already.
- 89: the call was right but its station had gone, its patience ending between its call and our
  answer. A station that has just called and hears its call now stays. This helps every operator:
  the human 117.4 → 123.0, the perfect decoder 173.3 → 179.3.
- 27: all he sent was copied and we sent again; in a few he gave his number before ours and then
  once more, and only `R` or `TU` was taken for the end. The same number again, with nothing else
  copied, ends the QSO too.
- The rest: a wrong call sent (82), the answer misread (104) or not copied (13).

Pileup and four S&P runs come out as before, Single the same on average. Tried and not taken: a
call copied near another station's run answered when it begins just after our transmission (+0.2 ±
2.1, busts 7 → 23), or only when heard the round before too (+1.5 ± 1.4); the skimmer's copy of
the single decoder's own station (-2.4 ± 3.5).

Runs are repeatable now: a tie between two copies was settled by a hash table's order, which
changed from run to run (one seed of Single gave 96, 138 or 144 QSO/h; the mean is the same).

The first three rows moved with the callsigns first (before them the app made 138.6, 111.8 and
97.2). The human model and the perfect decoder hear the other runners too and use the same rules (the
perfect decoder's busts in the run come from them). The figures before this section were
measured on the earlier conditions, and with the human's ear at -15 dB and no static: so he made
160.0, 125.7 and 137.8 in the first three rows (133.4 when the contest was first measured).

**S&P: called whatever the others do** (2026-12-23; the rule is the user's: in a real pileup one
calls regardless of the others). 120 seeds, both rules in the same new conditions: 43.1 → 55.0
QSO/h (+11.9 ± 1.4; +11.7 and +12.1 on the two halves); app − human -9.8 ± 1.5.

| | Old rule | New rule | Human |
|---|---|---|---|
| Called, of the chances | 57% | 88% | 95% |
| Answered and read, of the calls | 44% | 42% | 45% |
| Calls he could not hear | 70 | 132 | 117 |
| His answer to us not read | 67 | 102 | 52 |

- **What was wrong.** After any word not known to end his overs we waited for 10 units of silence.
  The others calling near his pitch passed for his going on, and the count began again.
- **The rule now** (`Sp::invites`): his words decide, not silence. With his call out we call, a TEST
  that may follow or not; where his overs are known to end in TEST it is waited for. After `TU`
  alone, whose sender may go on with his call, a word gap; with a carrier on near his pitch 24
  units, by when a letter would have been read: the start of his call, or of a caller's exchange, is
  waited for, anything else is not (`Sp::goes_on`).
- **The human and the rivals use the same rule.** A rival who has heard an over of the runner knows
  how they end; a new one does not.
- **The runner hears what is left of a call begun over his own over**, and takes it with half of it
  or more heard (an assumption; before, a call begun over 0.3 s early was lost whole).
- On the way: the human's ear gave a word only once it was whole, so he called over a runner in the
  middle of his call; letters come one by one now.
- Also: a TU run into the caller's exchange (`1KTU`) is the runner's; a caller's TU is known by the
  call and 5NN before it when the state was misread; a whole call three letters or more from ours is
  another's (JL1MEN).
- Tried and not taken: keeping the peek's words and the silence measured after them while others
  call (+0.2 ± 1.1 under the old rule).

The earlier S&P figures (56.6 for the app, 59.8 human) are of the old conditions and do not compare:
the rivals call sooner now.

**What is left to the human** (about 10 QSO/h, the same 120 runs), in two halves:
- **Fewer calls** (about 5). Of the 415 more chances missed within 1 s, 353 were overs of `TU` alone,
  most often not read at all, or read and then the wait to tell his call from the others'.
- **Answers not turned into a QSO** (about 5). He answers the app and the human alike, 45% of the
  calls. After 273 of 1499 answers the app never sent its number (the human 207 of 1630): in 182 hardly
  anything of our call was copied.

Tried on these and not taken (+0.4 ± 0.8 over the 120 runs): the peek at all times while his answer
is awaited, `AGN?` by his words and the time passed instead of silence, and our call split from a
report run into it (`JL1NIE5NN`). `AGN?` was no longer held back (45 → 17), but as many more failed
after it (31 → 57). The peek at all times while waiting for his over to end reads his TU no sooner
(0.18 s after it either way) and sent more calls over his call (-1.5 ± 1.8, 60 runs). While a
station sends, only the peek's last letter is unsure: 14 of 59817 were wrong before it
(`PEEK_GATE=0 peek_latency`).

Not simulated: a caller who sends a wrong call, callers zero-beaten on top of each other more
often than our spread gives, conditions that change over the hours, how often stations really
call twice (the dupe rate is assumed), and how many callers a W runner on 40 m really has.

## CoreS3: both sides of a QSO, and the caller after our CQ, without a tap (2026-12-19)

The operator decides the CoreS3's station (design A: no switch mid-QSO), but the user found
that listening to a POTA QSO showed only the activator, and could not tap the caller in time.
Within `manual_hz` (40 → 100 Hz) of where the operator put the channel:

- **Following the other side while listening.** Moving once the station has not keyed for
  0.8 s, on the detector's 1.5 s average, came 0.85-2.6 s after the caller began (the station
  still looked present for 1.5 s after it stopped, and a new one had to show in two looks 0.5 s
  apart), so its first characters went. Judged instead each 0.1 s on the newest spectra:
  0.25-0.5 s. A single 0.1 s of noise or a weak station passes 6 dB over the floor about every
  second, so the station counts as keying only within 12 dB of its own level, and a new one
  from 12 dB over the floor. On a recorded IC-705 pileup the callers' replies now read
  (`2I1PVR`, `BK GM UC5N/BK`, `73 TU E E`; before, nothing), and on a recorded QSO the
  partner's side as the PC app reads it.
- **Not inside our own QSO.** On the CQ corpus (`data/wifi_cq`, S1b, 100 min, 212 calls)
  following others cost calls (86 → 80) and wrote tail-enders' text (64 → 136): it is off for
  60 s after our transmission.
- **The first caller after our CQ, by the same quick look.** The detector took him 1-2 s late
  and lost the start of his call. Taking the first station that keys within reach, then for
  1.5 s a nearer one, and reading again from where the receiver came back (at most 1.5 s; each
  second read again costs about 8 s of lag at 88% CPU): calls copied right 88 (the old ±40 Hz)
  → 118, transmissions not read at all 44 → 9 of 325, CER 35.6 → 21.3%; text from others 52 →
  133 (the first to key is sometimes a tail-ender, until the nearer one starts). Waiting 0.4 or
  0.8 s for the others to start before choosing lost calls (87, 81).

## CoreS3: H0b on the board, the catch-up, S1 taught by H0b (2026-12-18)

- **H0b runs on the CoreS3 but falls further behind.** 20 minutes of the CQ corpus over the
  network (fake_radio), the board's front end: 312 ms a model step against S1's 251 ms; over
  0.8 s behind for 136 s in all (S1: 83 s), over 2 s for 36 s, 3.7 s at most (S1: 3.0 s). On
  the host with the board's settings H0b reads CQ as S1 (14.1 against 14.2%) and QSOs better
  (16.4 against 18.3%). The CoreS3 keeps S1.
- **The catch-up is needed.** On a lock the front end replays the last 3 s of the new channel
  (`Config::catchup_s`, `decode_stream --catchup S`); that burst of model steps is what puts
  the decoder behind. Shorter, on the host with the board's settings (S1, CER against 3 s):

  | Catch-up | CQ | QSO |
  |---|---|---|
  | 2 s | +0.2 | ±0 |
  | 1.5 s | +0.3* | ±0 |
  | 1 s | +4.5* | +1.1* |
  | 0 s | +13.0* | +2.4* |

  Calls read on the CQ corpus: 144 (3 s), 120 (1 s), 86 (0 s). With no catch-up at all the
  model runs only 7% fewer steps. The default stays 3 s.
- **S1's shape taught by H0b, not adopted.** `st96x4` from S1, H0b's checkpoint as the teacher
  (`--teacher models/s3/h0/best.pt`, frozen, its 46 classes as they are) with the KL term on
  the long clips too (`--kd-long`, `--kd-delay 0`: both models see one chunk ahead), otherwise
  S1's B recipe (`runs/train_kdh0.sh`, `runs/train_kdh0r.sh`). K4: 4k steps; K12: 12k steps;
  K4r: K4 with words sent twice (`--long-repeat 0.3`). Against S1, same front end:

  | | S1 | K4 | K12 | K4r | H0b |
  |---|---|---|---|---|---|
  | QSO corpus | 20.0 | 18.3* | 17.5* | 17.7* | |
  | CQ corpus | 14.1 | 14.1 | 14.0 | 14.0 | |
  | −8 dB, poor fading | 23.1 | 17.5 | 16.2 | 16.6 | 18.8 |
  | −8 dB, flutter | 70.6 | 40.7 | 35.0 | 40.1 | 40.3 |
  | −8 dB, QRN | 9.8 | 6.3 | 6.9 | 5.9 | 7.6 |
  | Strong-signal errors (3 corpora) | 3 / 19 / 248 | 4 / 22 / 253 | 8 / 31 / 262* | 2 / 20 / 252 | |

  Characters read with no station: 0 for each (S1: 4 an hour). K4 loses `R R` and `E E E E`
  to one letter as S1's B did; K4r keeps those but drops letters of callsigns. On four new
  strong corpora (`data/wifi_strong4`-`7`, seeds 1014-1017, 240 scenes, 3,073 callsigns):
  callsigns read wrong S1 8, K4r 15 (+0.23 points, +0.07 to +0.40), H0b 5 (−0.10, −0.30 to
  +0.07); character errors S1 48, K4r 51, H0b 27 (−0.055, significant). Almost
  all are a letter dropped. S1's are mostly the call's first letter (`JE8D` → `E8D`, `JK0TZ` →
  `K0TZ`); K4r drops those too and letters anywhere in the call besides (`ZL3XPC`, `BY1ACS`,
  `HL6DNK`, `K0AEQ` lose a middle letter, `JP2X` → `JP2`, `7K7J` → `7K7`); H0b's are a middle
  or last letter (`JG3OX` → `JG3X`, `JP2X` → `JP2`). On the first three strong corpora S1 25,
  K4r 27 (21 and 22 of them in the first seven transmissions of `data/wifi_strong3`, which
  both lose whole). Callsign errors come first, so the CoreS3 keeps S1.

## CoreS3: S1's lost first letters, and a lock the operator decides (2026-12-18)

- **What is lost.** S1's errors on strong signals that looked like `R R` read as one `R` are
  the first letter of a transmission dropped: the second `R` is read sharp 11-18 frames
  later. It happens only after a pause of 2.2-5 s (none of 81 after under 1 s) and only to
  short letters that start with a dit (`R`, `E`, `H`); `T` (50) and longer letters (486)
  never. The float model at the station's exact frequency does it too, so neither int8 nor
  the lock is the cause, and with a constant gain in place of the AGC S1f still drops 4.
  Share of transmissions' first letters read with a top probability under 0.9 on the first
  four strong corpora: S1 4.6%, S1f 7.1%, S1's B 9.5%, H0 0.8%, H0b 0.4%; every other letter
  0.3-0.6% for all of them.
- **Not the labels.** In the long clips a transmission's first letter is often not there to
  hear (faded or under −6 dB: H0b reads 14-35% of them wrong against 7-30% of the other
  letters). Training S1's B again with no CTC term on a long clip whose first letters H0b
  does not all read (`--long-judge`, 21% of the long clips) left the first letters as they
  were (9.4% against 9.5%); the option is gone again.
- **The cause: BatchNorm statistics that are not the weights'.** `best.pt` holds the EMA of
  the weights with the running BatchNorm statistics averaged beside them; those statistics
  belong to the raw weights of the last thousand steps, not to their average. A fine-tune
  (high learning rate, 4k steps) widens the gap. Re-estimated for the EMA weights on 100
  training batches (`scripts/bn_recal.py`, or the training mix with or without fading):
  first letters under 0.9 S1 4.6 → 1.8-2.4%, S1's B 9.5 → 5.3%; first letters dropped on
  the first four strong corpora S1 6 → 1-2, S1's B 21 → 6. `train.py` now does this before
  every evaluation (`--bn-recal 100`): what is evaluated and saved is the re-estimated copy.
- **S1's B re-estimated keeps its fading gains and reads strong signals as S1 does.** The
  board's path on the host (int8, the board's front end, whole streams):

  | | S1 | S1's B | S1's B re-estimated | S1 re-estimated |
  |---|---|---|---|---|
  | Strong corpora 1-3, character errors | 270 | 290 | 271 | 262 |
  | Strong corpora 4-7, character errors | 48 | 85 | 40 | 29 |
  | Strong corpora 4-7, callsigns wrong (of 3,073) | 8 | 19 | 7 | 4 |
  | −8 dB, poor fading / flutter | 24.2 / 70.9 | 18.6 / 35.4 | 18.5 / 33.9 | 23.5 / 68.0 |
  | QSO corpus (one scene a process): CER, calls of 621 | 17.3, 434 | 15.3, 449 | 15.0, 449 | 17.3, 432 |
  | CQ corpus (likewise): CER, calls of 212 | 14.3, 142 | 14.0, 144 | 13.6, 147 | 13.6, 146 |

  Of the strong-signal differences, doubled letters lost are S1 12, S1's B re-estimated 5,
  S1 re-estimated 2; the rest are the same errors in all three.
- **The lock: the operator decides (`Config::manual`).** The board's lock could change
  station within a contact (the reselect window takes any peak when the station is missed
  once, the turnover reads the decoded text, the AFC drifts onto a neighbour, the partner
  hold runs out) and replayed 3 s on every lock, which puts the decoder behind. In the new
  mode the channel takes the station nearest where the operator put it (the pitch, or the
  station tapped), follows it within `manual_hz` (40 Hz) of that place, never moves to
  another by itself and never replays; only the dial and a tap move it. With
  `manual_rearm`, back on receive it takes whoever answers within reach (an activation's
  next chaser). Whole streams on the host, S1:

  | | Board's lock | Manual | Manual + re-arm |
  |---|---|---|---|
  | QSO: CER, transmissions missed of 386, calls of 621 | 18.3, 13, 420 | 18.0, 17, 403 | 14.4, 10, 421 |
  | QSO: off the station 0.5 s into a transmission | 48 | 39 | 28 |
  | QSO: left the station mid-transmission | 19 | 10 | 9 |
  | QSO: time off the station | 8.3% | 6.1% | 2.0% |
  | CQ: CER, transmissions missed of 325, calls of 212 | 14.2, 1, 144 | 47.2, 81, 70 | 38.1, 53, 77 |

  Model steps per chunk fall 3% (QSO) and 8% (CQ). The CQ corpus's callers sit up to 98 Hz
  from the pitch (102 of 325 transmissions beyond 40 Hz) and the corpus has no taps: in the
  manual mode those need the operator. Of the 12 QSO transmissions the channel was mostly off,
  10 follow the previous scene's chaser with none of our transmissions between (a seam of the
  corpus); in the other 2 a noise peak near the old station was taken at the first detection
  after our transmission. Taking a station only once heard in two detections in a row cut that but
  lost more weak chasers (CER 15.4%, 12 missed): not kept.
- **One scene a process is not a whole stream for the lock.** `decode_parallel.py` starts
  every scene at the pitch: for the manual mode that is an operator who tunes each new
  station in (QSO 13.2%, 1 missed, against 18.0% and 17 over the whole stream); the board's
  lock 17.3% against 18.3%. Compare locks on whole streams.
- **Adopted for the CoreS3: S1b (S1's B re-estimated, `models/s3/s1b`) with manual + re-arm.**
  Whole streams on the host against S1 with the board's lock: QSO 11.8% against 18.3%, 5
  transmissions missed against 13, calls 444 against 420; CQ 36.2% against 14.2% (callers
  beyond 40 Hz need a tap), calls 88 against 144. On the board, 20 minutes of the QSO corpus:
  11.5% (host 14.2%), at most 1.0 s behind.
- **H0b (the app's model) re-estimated the same way: no change, not swapped.** The app's path
  (float ONNX at the station's frequency): strong corpora 1-3 24 → 25 character errors, 4-7
  30 → 28, callsigns 7 → 6; −8 dB fading within 0.2 points, flutter 37.5 → 35.5 (16 scenes).
  H0b hardly loses first letters to begin with (0.4% under 0.9).

