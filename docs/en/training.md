# Training the model

[日本語](../ja/training.md)

This guide is for people who want to train the model further, train a variant, or
reproduce the current models: H0b, which every DistillCW program runs, and S1b, the CoreS3's.
It covers the setup, how the distillation works, the recipes that produced them (and
st96la_c, 0.1.0's model, before them), every training flag, how a model is judged, and how a
new one gets into the programs.

The rule that decides every change in this project: **strong signals must stay error-free.**
On the air a strong signal read wrong costs a QSO or logs a wrong call, while a weak signal
is already hard by ear. A model is adopted only if its strong-signal character error rate
stays 0 and the app works more QSOs an hour with it (section 7).

## 1. Setup

You need a GPU with PyTorch. The models here were trained on an AMD Radeon RX 7900 XTX
with ROCm; an NVIDIA GPU with CUDA works the same way (PyTorch calls both `cuda`).

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/rocmX.Y   # or the CUDA build; see pytorch.org
pip install -r requirements.txt
bash scripts/setup.sh                 # clones e04/deepcw-engine (the teacher) into third_party/
python scripts/verify_teacher.py      # the teacher in PyTorch == ONNX Runtime, at every SNR
```

`verify_teacher.py` should report 100% argmax agreement and a maximum difference of about
1e-4 to 1e-3. A smoke run on the CPU checks the whole loop in a few minutes:

```bash
python -m deepcw_distill.train --preset st96 --device cpu --steps 30 --workers 0 --eval-every 30 --eval-clips 4 --out runs/smoke
```

Optional data:

- `JTDX_ALLCALL7=/path/to/ALLCALL7.TXT`: real callsigns for the pileup scenes (90% of
  calls). It comes with JTDX.
- The W1AW evaluation set (real code practice transmissions from ARRL, section 7.2).

## 2. How it works

**Teacher.** DeepCW's `model.onnx` (Conformer-CTC, 3.6 M parameters, sees the whole 12 s
window in both directions). `teacher.py` loads its ONNX weights into the same PyTorch
class as the students and runs it on the GPU, reproducing its int8 front end.

**Loss**, per output frame:

```
L = α · CTC(student, label) + (1 − α) · τ² · KL(teacher_τ ‖ student_τ)
```

Students keep the teacher's output stride (one frame per 30 ms), so frames align one to one.
A causal student emits later than the bidirectional teacher; `--kd-delay D` compares student
frame *t* with teacher frame *t* − *D* (4 for streaming students). Used: α = 0.5, τ = 2.

**Data.** Every clip is synthesised on the fly by CPU workers (no clip is seen twice);
the spectrogram is computed on the GPU, bit-identical to DeepCW's preprocessing. A batch is
64 clips of one length, 4, 8 or 12 s.

**Evaluation and checkpoints.** Every `--eval-every` steps the EMA weights are evaluated
(section 7.1) and written to `runs/<out>/log.jsonl`. Before that, a copy of them gets
BatchNorm statistics of its own, re-estimated on the next `--bn-recal` training batches: the
running statistics averaged beside the weights do not match the averaged weights, and the
fine-tunes of S1 that kept them lost the first short letter of a transmission after a gap
(results.md). The copy is what is evaluated and saved. `best.pt` holds the EMA weights that
did best on the strong-signal sets (`--select strong`); `last.pt` holds the full training
state for `--resume`; `--keep-every N` keeps `stepN.pt` snapshots.

**Streaming students** (`st*` presets) are causal: causal front-end convolutions with
BatchNorm, RoPE positions, chunk attention (a 16-frame chunk sees itself and the 10 chunks
before it, 4.8 s), causal depthwise convolutions. With `la` (look-ahead), only the top layer
also sees the next chunk. Every computation can therefore run chunk by chunk with explicit
state, which `streaming.py` exports as a fixed-shape ONNX.

## 3. Presets

| Preset | Width | Layers | Heads | Streaming | Parameters | Notes |
|---|---|---|---|---|---|---|
| `teacher` | 192 | 6 | 6 | no | 3,614,346 | DeepCW itself |
| `s128x6`, `s128x4`, `s96x6`, `s64x6` | 128–64 | 6 / 4 | 4 | no | 1.63 M – 0.42 M | whole-window students |
| `svd16` … `svd64` | 192 | 6 | 6 | no | 0.72 M – 1.99 M | the teacher with every projection factorised at rank R by truncated SVD |
| `st128`, `st96` | 128 / 96 | 6 | 4 | yes | 1.62 M / 0.92 M | chunk 0.48 s, 4.8 s of past |
| `st96la` | 96 | 6 | 4 | yes, 1 chunk look-ahead | 0.92 M | st96la_c (0.1.0) is this preset |
| **`st120la`** | 120 | 4 | 4 | yes, 1 chunk look-ahead | 0.96 M | **H0b is this preset with `--left-chunks 2`** (section 4.2) |
| **`st96x4`** | 96 | 4 | 4 | yes, 1 chunk look-ahead, 2 past chunks | 0.63 M | **S1b (the CoreS3) is this preset**: linear layers about 36% cheaper than `st120la`'s |
| `st128la` | 128 | 6 | 4 | yes, 1 chunk look-ahead | 1.62 M | tried for a fixed station (the skimmer, `runs/st128la_fx`); with 10 past chunks it dropped whole words mid-transmission and was not adopted ([model_family_plan.md](model_family_plan.md)) |
| `st120c` | 120 | 4 | — | yes, 1 chunk look-ahead | 0.93 M | `st120la` with `--left-chunks 2` and no attention: a second conv module (causal kernel 48 = 1.44 s, the top layer's 16 frames ahead) as the token mixer (`mixer="conv"`); the attention-free ablation: 1.3 points worse than attention on the S3 QSOs (`docs/ja/wifi_eval.md`), not faster on the CoreS3 |

Width and layers can also be set with `--d-model`, `--layers`, `--heads`; chunking with
`--chunk` and `--left-chunks`. A new variant should normally be a new config field and
preset in `model.py`, not a new class. `--init` copies every weight whose name and shape
match and starts the rest fresh (it says how many), so a variant can start from a trained
model.

**Keep the stacked context inside the training clips.** A layer attends to its own chunk
and `left_chunks` before it, and its depthwise conv adds `conv_kernel` − 1 frames; layers
stack, so an output depends on up to `layers × ((left_chunks + 1) · chunk + conv_kernel − 1)`
frames of the past: 22.8 s for `st120la` (4 layers, 10 past chunks), 34.2 s with 6 layers.
Training clips are at most 12 s and every one starts from a zero state, so in training that
window always holds the clip's start; on live audio past 12 s it never does, a state the
loss never constrained. That is where the "noise stops a causal model" pitfall (section 9)
comes from. With `--left-chunks 2` (7.4 s for 4 layers) and clips of 8 and 12 s, the later
part of each clip trains the steady state, and the model no longer needs the idle reset
(section 9). Measured on continuous streams: `s3L2` without the reset beat `st120la` with it by
11 points on the QSO corpus, and long clips of several transmissions (`--long-frac 0.3`)
removed the remaining loss after short gaps (model_family_plan.md, steps 2 and 4). The app and
the CoreS3 decide the reset from this figure (`needs_idle_reset`, `Config::idle_reset_s`).

## 4. The recipes

### 4.1 st96la_c (DistillCW 0.1.0)

Four stages, each starting from the previous weights (`--init` copies the weights and starts
a fresh optimiser): about 225,000 steps in all.

```bash
export JTDX_ALLCALL7=$HOME/src/WSJT-X/ALLCALL7.TXT
W1AW="--eval-w1aw data/w1aw/eval.npz"

# 1. Base distillation from scratch (150k steps, about 4.8 h)
python -m deepcw_distill.train --preset st96 --out runs/st96 --alpha 0.5 --kd-delay 4 $W1AW

# 2. Noise-reference jitter, shorter word gaps, run-together prosigns, cut numbers (40k)
AUG="--farnsworth 0.05 1.8 --norm-causal 0.3 --norm-jitter-p 0.5 --norm-jitter 1.0 --teacher-amp --compile $W1AW"
python -m deepcw_distill.train --preset st96 --out runs/st96n --init runs/st96/best.pt \
  --alpha 0.5 --kd-delay 4 --lr 5e-4 --steps 40000 $AUG

# 3. One chunk of look-ahead + prosign tokens (20k; the 10k snapshot was kept)
python -m deepcw_distill.train --preset st96la --prosign-tokens --out runs/ab_st96la --init runs/st96n/best.pt \
  --alpha 0.5 --kd-delay 4 --lr 3e-4 --warmup 500 --steps 20000 --seed 11 --keep-every 5000 $AUG

# 4. The skimmer's channel (AFC + FIR) and pileup scenes (25k)
python -m deepcw_distill.train --preset st96la --prosign-tokens --out runs/st96la_c --init runs/ab_st96la/step10000.pt \
  --alpha 0.5 --kd-delay 4 --lr 3e-4 --steps 25000 --pileup-frac 0.15 --channel-synth 0.5 --channel-err 22 \
  --ctc-gate 0.3 --ctc-gate-scope pileup --eval-pileup 48 --seed 13 $AUG
```

Why each stage exists, and what was tried and dropped, is in [docs/ja/notes.md](../ja/notes.md)
and `docs/training_plan.md` (written at the time, before results.md). st96la_c needs the reset
after silence (section 9); the current models do not.

### 4.2 H0b and S1b: how the current models were made

H0b is the model of every DistillCW program since 0.2.0 (the app, the web version, the
skimmer, the C API, the CLI): `models/s3/h0/h0.dcwt`, run in int8, and as ONNX
`apps/distillcw/models/model_stream.onnx`. S1b is the CoreS3's (`models/s3/s1b`). Both come from one recipe in two sizes
([model_family_plan.md](model_family_plan.md)). Each folder in `models/s3/` keeps the
checkpoints and a `cmd.sh` with the exact commands.

```
DeepCW teacher (3.6 M)
 ├─ st120la from scratch, 150k steps, --mid-start 0.3 (ms150k)
 │   └─ + 60k steps on the CoreS3's scene mix (--scene-mix s3, st120la_s3; 6 past chunks)
 │       └─ 2 past chunks, 50k steps (s3L2; best.pt = step 14k)          models/s3/s3L2
 │           └─ + long clips, 10k steps (H0, step 6k)                     models/s3/h0
 │               └─ + carriers in the long clips, 4k steps
 │                   └─ + fading and flutter in the long clips, 4k steps = H0b (the app)
 └─ st96x4 from scratch, 150k steps on the scene mix (s3d96; step 110k)   models/s3/s3d96
     └─ + long clips, 10k steps (step 10k), + carriers, 4k steps = S1        models/s3/s1
         └─ + fading and flutter, 4k steps (S1's B)
             └─ BatchNorm statistics re-estimated for the EMA weights = S1b (the CoreS3)
                                                                          models/s3/s1b
```

What each step changed, and the measurement that decided it (CER on the simulated corpora of
[wifi_eval.md](../ja/wifi_eval.md), decoded with the device's front end and int8 path; paired
differences with 95% intervals are in the linked sections):

| Step | What it fixed | Decided by |
|---|---|---|
| `--mid-start 0.3` (ms150k) | Copying from the middle of a transmission (after tuning across one) | dial-turning scenes 27.7 → 10.2%, sweep 13.4 → 6.0% against the app's model of the time ([wifi_eval.md](../ja/wifi_eval.md), 2026-12-15) |
| Scene mix `s3` | One wanted station, the strongest near the pitch: the CoreS3's and Single mode's job | the same corpora with the device's front end (wifi_eval.md) |
| 2 past chunks (7.4 s of context) | A causal model stops decoding after a few seconds of noise when its context outlives the 12 s training clips; with 2 past chunks it never does, and needs no reset after silence | QSO corpus 29.9 → 18.6% against the app's `st120la` with its reset ([model_family_plan.md](model_family_plan.md), step 2; section 3 and 9 here) |
| Long clips (`--long-frac 0.3 --long-dur 36`) | The start of an over lost when it follows another by a few seconds | strong-signal errors 248 → 4 (H0) and 331 → 7 (S1), QSO and CQ within ±1 point (model_family_plan.md, step 4) |
| Carriers (`--long-carrier 0.5`) | A tune-up carrier read as `0` | characters read from carriers in an hour: 32 → 0 and 20 → 2 (s3L2 → H0), 32 → 4 and 22 → 0 (s3d96 → S1), on two corpora ([results.md](results.md), decode accuracy) |
| Fading and flutter (`--long-fading 0.5 --long-flutter 0.1`) | Weak signals were lost to fading, not to their SNR: H0 read 0.6% at −8 dB unfaded, 24% in poor fading, 64% in flutter | flutter at −8 dB 64 → 40% (H0), 63 → 37% (S1); other fading, QRN, strong signals unchanged; demo 180.6 against 178.2 QSO/h (results.md, "Flutter, A/B") |
| BatchNorm re-estimated (`scripts/bn_recal.py`, now `train.py --bn-recal`) | S1's B dropped the first letter of a transmission (`R R` read `R`): the statistics saved with the EMA weights were the raw weights' | first letters read under 0.9 probability 9.5 → 5.3%; strong-signal character errors 85 → 40 (S1: 48); flutter at −8 dB 70.9% (S1) → 33.9% ([results.md](results.md), "S1's lost first letters") |

The model for each device is chosen by speed as much as by accuracy: H0b runs on the CoreS3
too and reads the same CQ corpus (14.1 against 14.2%), but a step takes 312 ms against S1's
251 ms and the text fell over 0.8 s behind for 136 s in 20 minutes against 83 s (results.md,
"H0b on the board"). On the desktop there is time to spare, so the app takes the wider model.

### 4.3 Tried and dropped

| Tried | Result | Where |
|---|---|---|
| 10 or 3 past chunks instead of 2 | Better only with the reset after silence; without it 18.0 / 7.9% on the sweep against 4.1% | section 9; wifi_eval.md |
| Reach alone (step 3 of the plan) | Not needed: 2 past chunks already won by 11 points | model_family_plan.md, step 2 |
| `st120c`, no attention (a second conv module) | 1.3 points worse on the QSOs, not faster on the CoreS3 | section 3 |
| `s3d96` fine-tuned on newer scenes (50k steps) | No gain on CQ or QSO | `models/s3/README.md` |
| Long clips with noise gaps (before 2 past chunks) | Did not stop the noise stall; hurt strong signals in pileups | section 9 |
| Words sent twice in the long clips (`--long-repeat`) | Aimed at `R R` read as `R`; the cause was elsewhere (BatchNorm) | results.md, "S1 with fading" |
| No CTC term on long clips with unhearable first letters (`--long-judge`) | First letters unchanged (9.4 against 9.5%); removed | results.md, "S1's lost first letters" |
| S1's shape taught by H0b (`--teacher`, `--kd-long`) | Better on the QSO corpus but more callsigns read wrong on strong signals (15 against 8) | results.md, "H0b on the board" |
| H0b on the CoreS3 | Same accuracy, more lag | above |
| BatchNorm re-estimated for H0b | No change (H0b hardly loses first letters); not swapped | results.md |
| A wider host model | Not built: widths 96 and 120 scored the same | model_family_plan.md, step 4 |

## 5. Training data

| Kind | Flag | What it is |
|---|---|---|
| Synthetic CW | always | 12–40 wpm, dah ratio 2.6–3.6, hand-sent jitter, rise 2–8 ms, pitch 450–1150 Hz with drift, QSB, impulse noise (QRN), one weaker interfering station (QRM, at least 6 dB down), empty clips (3%). SNR: −18 to −6 dB 60%, −6 to +10 dB 30%, +10 to +40 dB 8%, noise-free 2%. Text: callsigns, operating words, numbers, random strings |
| Pileup scenes | `--pileup-frac P` | Calls after a CQ and exchanges, several stations with their own pitch, timing, speed, keying, level and fading (Watterson), one wanted station labelled. The teacher hears **only the wanted station** in the same noise (privileged distillation), so the student learns to pick it out |
| Zero-beat pileups | `--zerobeat-frac P` (share of pileup scenes) | Most callers at the DX's frequency. Where another caller overlaps the wanted one within 10 Hz and 3 dB (`pileup.MASK_HZ`, `MASK_DB`), the clip is marked: no one can separate them, by ear or by model. `--zb-no-kd` drops the KL term on such clips |
| Skimmer channel | `--channel-synth P` | A share P of ordinary clips passed through the app's channel: shifted to 800 Hz, FIR of a width from `--channel-bw` (40–100 Hz), tuning error from `--channel-err` |
| The CoreS3's scenes | `--scene-mix s3` (with `--pileup-frac`) | Instead of the skimmer's mix (`pileup.SCENES`: 40% dense pileups of 3–10 callers), the scenes of a SOTA/POTA activation (`pileup.SCENES_S3`). 60% are callers after our CQ: 1–3 stations (50/30/20%), 70% within 30 Hz of our pitch and all within 100 Hz, calling 0.3–1.5 s into the clip. The strongest is the wanted one (we answer it); a caller in the same channel is at least 6 dB down, and 0–2 more stations call 150–600 Hz away. 28% are QSOs, 12% have nobody in the channel. In every scene a caller sends the call once (85%; 7% twice, 8% `DE` and the call), as POTA's CW guide and pileup etiquette have it: until 2026-12-16 it was twice in 40% |
| Long clips | `--long-frac P --long-dur S` | Clips of S seconds with stretches of noise between transmissions |
| Carriers in them | `--long-carrier P` | Chance that a stretch of noise of 3 s or more holds an unkeyed carrier, labelled as nothing (0.5 for H0 and S1) |
| Fading in them | `--long-fading P` | Chance that a transmission comes through Watterson fading (CCIR good, moderate or poor); long clips are CTC only, so the teacher (worse on fading) teaches nothing there (0.5 for H0) |
| Flutter | `--long-flutter F` | Share of those faded transmissions under auroral flutter (10 Hz Doppler spread) instead (0.1 for H0) |
| Words twice | `--long-repeat P` | Chance that a word is sent twice (R R, 5NN 5NN, a call twice); half of the doubles are short words (0.3 tried on S1) |
| Real recordings | `--real-dir DIR --real-frac P` | Unlabelled `.wav` files: KL only |

The spectrogram normalisation is perturbed for the student only (`--norm-causal`,
`--norm-jitter-p`, `--norm-jitter`) so that it does not depend on one exact noise
reference: live decoding estimates the noise from the past 6 s, training by default from
the whole clip.

## 6. Flags

`python -m deepcw_distill.train --help` lists them all. The ones that matter:

**Model**

| Flag | Default | Meaning |
|---|---|---|
| `--preset` | `s128x6` | Section 3 |
| `--prosign-tokens` | off | BK, KN, AR, SK as one class each (46 classes); folded back to 42 at export |
| `--chunk`, `--left-chunks` | from preset | Streaming chunk (frames of 30 ms) and past chunks attended |
| `--attn-left`, `--attn-right` | none | Local attention for whole-window students (a training mask only; no cached inference) |

**Optimisation**

| Flag | Default | Meaning |
|---|---|---|
| `--steps`, `--batch` | 150000, 64 | |
| `--durations` | `4,8,12` | Clip lengths in seconds, one per batch, drawn in turn (`8,12,12` for models with 2 past chunks, so the later part of each clip trains the steady state: section 3) |
| `--lr`, `--warmup`, `--weight-decay` | 1.5e-3, 3000, 0.01 | Linear warm-up, then cosine decay to 5% of `--lr`. Use 3e-4 to 5e-4 when continuing from trained weights |
| `--alpha`, `--tau` | 0.3, 2 | CTC weight and KL temperature (0.5 used for all streaming models) |
| `--kd-delay` | 0 | Teacher frames the student may lag (4 for streaming) |
| `--teacher` | DeepCW's `model.onnx` | The teacher: DeepCW's ONNX, or one of our checkpoints (`.pt`, e.g. `models/s3/h0/best.pt`, frozen, run over the whole clip; with 46 classes it teaches the prosign tokens as they are) |
| `--kd-long` | off | The KL term on the long clips too (needs a `.pt` teacher: DeepCW's 12 s window cannot read them) |
| `--blank-weight` | 1.0 | Lower the KL weight of frames the teacher is sure are blank |
| `--kd-max-snr` | none | Above this SNR, CTC only |
| `--peak-floor` | 1e-3 | Noise-floor clamp relative to the clip's peak (as the reference preprocessing; leave it) |
| `--ctc-gate G`, `--ctc-gate-scope` | none, `pileup` | Drop the CTC term on clips where the teacher, hearing the wanted station alone, copies the label with a character error rate above G (0.3 = 30%): the label is not readable there, and the KL term teaches "unsure" instead of a guess |
| `--init` / `--resume` | | Start from weights with a fresh optimiser / continue a run from `last.pt` |
| `--amp`, `--teacher-amp`, `--compile` | bf16, off, off | Mixed precision for student / teacher; `torch.compile` |
| `--compile-teacher`, `--compile-mode`, `--fused-adam`, `--compile-loss` | off, default, off, off | Compile the teacher too; `reduce-overhead` = CUDA graphs; AdamW's fused kernel (it also moves the non-finite check onto the GPU); compile the features and KL term (no gain measured). See section 9 for the CUDA speed-up |
| `--mid-start P` | 0 | Share of synthetic clips that join a transmission 0.3–4 s in (the cut word is not labelled) |
| `--scene-mix` | `skimmer` | Which operating scenes `--pileup-frac` draws: `skimmer` (dense pileups) or `s3` (the CoreS3's, section 5) |
| `--channel-bp` | 0.8 | Share of pileup clips seen through the skimmer's channel (40-100 Hz, the station at 800 Hz); the rest through a ~500 Hz rig filter (1.0 for H0 and S1) |
| `--channel-bw LO HI` | 40 100 | Width range of the channel view, Hz, for `--channel-synth` and the scenes (the CoreS3 uses 50; its run used 40 70) |
| `--ema` | 0.999 | EMA of the weights (what is evaluated and exported) |
| `--time-parts N`, `--profile N` | off | Time N steps by part of the step (CPU time and GPU time from CUDA events) / profile N steps with `torch.profiler` (`<out>/profile.txt`, `trace.json`); each prints and stops. Used for the ROCm plan, [rocm_speed_plan.md](rocm_speed_plan.md) |
| `--workers` | 8 | Data-generation processes; raise it if it/s is CPU-bound |
| `--seed` | 0 | |

**Evaluation and checkpoints**

| Flag | Default | Meaning |
|---|---|---|
| `--eval-every`, `--eval-clips`, `--eval-snrs` | 2000, 64, `99,30,10,-10,-12,-14,-15,-16` | Synthetic evaluation (99 = noise-free) |
| `--bn-recal N` | 100 | Before each evaluation, re-estimate the BatchNorm statistics of a copy of the EMA weights on N training batches; that copy is evaluated and goes into `best.pt` and `stepN.pt` (`last.pt` keeps the running average). 0 = off |
| `--eval-strong-clips` | 300 | Size of the strong-signal sets |
| `--eval-w1aw`, `--eval-w1aw-snrs`, `--eval-w1aw-clips`, `--eval-w1aw-min-wpm` | none, `99,-10,-13`, 256, 12 | W1AW real-code set (section 7.2) |
| `--eval-pileup N` | 0 | N pileup scenes per kind, scored by the wanted station's call |
| `--select` | `strong` | Choose `best.pt` by the strong-signal sets; the overall CER only breaks near-ties |
| `--clean-max` | 0.3 | With `--select strong`: a checkpoint whose strong-signal CER (synthetic ≥ 10 dB and W1AW noise-free) is above this % wins only if none is under it |
| `--keep-every` | 10000 | Keep a `stepN.pt` every N steps |

## 7. Judging a model

### 7.1 During training

Each evaluation adds a line to `log.jsonl`:

| Field | What it is |
|---|---|
| `student_cer` | Character error rate (%) per SNR on the fixed synthetic set |
| `strong_cer`, `prosign_cer`, `fast_cer` | The strong-signal sets: +20 dB (300 clips), run-together prosigns, 35–40 wpm noise-free. **Must be 0** |
| `*_teacher_cer` | The teacher on the same sets |
| `w1aw_cer` | Real code from W1AW, noise-free and with added noise |
| `pileup` | Per scene kind: share of wanted calls read right (`call`), wrong calls, CER |

### 7.2 The W1AW set

Real machine-sent code at 10–40 wpm from ARRL's W1AW code practice archive, cut into
segments of up to 11.5 s with their text. The audio belongs to ARRL: keep it in `data/`
(ignored by git) and do not redistribute it.

```bash
python -m deepcw_distill.w1aw fetch --out data/w1aw/raw --per-speed 2
python -m deepcw_distill.w1aw build --raw data/w1aw/raw --out data/w1aw/eval.npz --device cuda
```

### 7.3 After training: ONNX and scenes

```bash
python -m deepcw_distill.export runs/X/best.pt --out export/X.onnx      # also writes export/X_stream.onnx for st* presets
python -m deepcw_distill.evaluate third_party/deepcw-engine/model.onnx export/X.onnx --w1aw data/w1aw/eval.npz
python scripts/eval_pileup.py --clips 96 --model third_party/deepcw-engine/model.onnx --model export/X.onnx
python scripts/stream_decode.py export/X_stream.onnx --synthetic 80 --snr -12     # the streaming path end to end
python scripts/export_tiny.py runs/X/best.pt --out export/X.dcwt                 # the form the programs run (BN folded)
```

The Rust programs run the `.dcwt` in int8, as the CoreS3 does; check that int8 copies as float32
does (`distillcw-cli file.wav --model export/X.dcwt` with and without `--float`). For a CoreS3
model, score it on the simulated QSO and CQ corpora with the device's front end
(`scripts/decode_parallel.py`, `scripts/compare_models.py`; the commands are in
`models/s3/README.md`).

### 7.4 The decision: QSOs an hour in the app's demo

Per-clip error rates do not show everything: behaviour on continuous audio, word timing and
how the picker uses confidence only show up when the whole app runs. `distillcw-cli --demo`
runs a 10-minute simulated pileup worked from the decoder's copy alone, with the built-in model
(H0b) unless `--model` names another `.dcwt`; the matrix script runs it over many seeds in
parallel and caches results:

```bash
cd apps/distillcw && cargo build --release -p distillcw-cli && cd ../..
M=$PWD/export/X.dcwt
python scripts/distillcw_demo_matrix.py --callers 10 3 --seeds 30 \
  --set base="--reliable-first --no-twice" --set new="--reliable-first --no-twice --model $M"
python scripts/distillcw_demo_matrix.py --callers 3 --seeds 60 \
  --set Sbase="--reliable-first --no-twice --few" --set Snew="--reliable-first --no-twice --few --model $M"
```

The lines report QSO/h, busted QSOs (logged with a wrong call), corrections and AGN?s.
Single mode varies by about ±5 QSO/h between sets of 30 seeds: use 60. A model is adopted
when strong-signal CER stays 0, no QSO is busted, and QSO/h rises. `--oracle` gives the
ceiling (a perfect decoder). (An ONNX model runs with a CLI built with `--features ort`.)

For the contest's search and pounce, where the delay of the last character matters, run
`cargo run --release -p distillcw-core --example sp_run -- 30 6` (30 minutes × 6 seeds; it
builds in H0b: change the path in `core/examples/sp_run.rs` to try another). For the skimmer,
compare the spots on the synthetic ALL JA bands (`distillcw-skim --iq` on files from
`skim/examples/allja_iq`, checked against their truth files; [results.md](results.md), "A
contest skimmer for the whole band").

## 8. Into the programs

Every program builds the model in from `models/s3/h0/h0.dcwt` (`include_bytes!` in
`apps/distillcw/gui/src-tauri/src/main.rs`, `web/src/lib.rs`, `skim/src/main.rs`,
`capi/src/lib.rs`, the default in `cli/src/main.rs`, and the core's examples and tests). To
adopt a new model:

```bash
mkdir models/s3/X && cp runs/X/best.pt runs/X/last.pt models/s3/X/       # keep the checkpoint, and a cmd.sh with the commands
python scripts/export_tiny.py runs/X/best.pt --out models/s3/X/X.dcwt
python -m deepcw_distill.export runs/X/best.pt --out models/s3/X/X.onnx  # writes X_stream.onnx(.json) too
python scripts/check_streaming.py --checkpoint runs/X/best.pt           # chunked == full sequence (~1e-6, 100% argmax)
cp models/s3/X/X_stream.onnx      apps/distillcw/models/model_stream.onnx
cp models/s3/X/X_stream.onnx.json apps/distillcw/models/model_stream.onnx.json
.venv-gui/bin/python scripts/make_distillcw_golden.py                  # Rust test data from the Python reference
grep -rl 'models/s3/h0/h0.dcwt' apps/distillcw --include=*.rs           # point these at models/s3/X/X.dcwt
cd apps/distillcw && cargo test --release -p distillcw-core
cd ../../embedded && cargo test                                         # distillcw-tiny against ONNX Runtime
```

`model_stream.onnx` is what `scripts/stream_decode.py` and the golden tests use, and the ONNX
attached to a release. `.venv-gui` is a small torch-free environment (numpy, onnxruntime,
soundfile). The CoreS3 firmware builds in the `.dcwt` named by `DISTILLCW_BLOB` at
build time (`embedded/cores3/build.rs`; S1b is `models/s3/s1b/s1b.dcwt`).

## 9. Pitfalls

- **The strong-signal floor.** A model can improve at −15 dB while picking up a 0.1–0.4%
  error rate on strong signals (typically two words run together at the start of a
  transmission). Always look at `strong_cer` and W1AW noise-free, not at the mean CER.
- **Noise stops a causal model.** After a few seconds of noise alone it stops decoding,
  in whole-window inference too. Per-clip evaluations cannot see this. For models with 10 past
  chunks (st96la_c) the decoder's reset after 4 s with no character handles it
  ([model.md](model.md), section 4); the current models, with 2 past chunks, do not need it. Training on long clips with noise gaps
  (`--long-frac`) did not remove it and hurt strong signals in pileups. The cause is the
  stacked context outliving the training clips (section 3). Fine-tuning the S3 model for
  50k steps on clips of 8 and 12 s with 10, 3 and 2 past chunks (2026-12-16, scored through
  the CoreS3's path, `docs/ja/wifi_eval.md`), the CER of the sweep without the reset went
  18.0 / 7.9 / 4.1% against 3.1 / 4.4 / 4.0% with it, and on 100 simulated S3 QSOs turning
  the reset off cost +2.9 points with 10 past chunks and +0.2 with 2. The 2-chunk model is
  as accurate overall (21.0 against 21.2% on the QSOs), a little worse below 18 WPM.
- **`--compile` on ROCm** gave non-finite losses for `st120la`; train it without.
- **Speed on CUDA** (RTX 4060, st120la, 2026-12-14). The model is small, so a step is
  bound by kernel launches and by the CPU waiting on the GPU, not by memory bandwidth (the
  7900 XTX's bandwidth did not help either). In it/s: defaults 6.5; `--teacher-amp` 7.6;
  `--compile` 10.0; updating the EMA with one `_foreach` call per group 10.7;
  `--compile-teacher` 12.7; `--fused-adam` 13.0; `--compile-mode reduce-overhead` (CUDA
  graphs) 14.0; no per-step wait for the GPU (lengths and indices kept on the CPU, the
  non-finite skip done by fused AdamW's `found_inf`) 15.0. `--compile-loss` gave nothing;
  more workers gave nothing. Losses are the same to 4 digits at step 600, and 5,000 steps
  from scratch had no non-finite step. Use
  `--workers 8 --teacher-amp --compile --compile-teacher --fused-adam --compile-mode reduce-overhead`.
- **Speed on ROCm** (RX 7900 XTX, st96x4, 2026-12-17): 14.3 it/s with
  `--teacher-amp --compile --compile-teacher --fused-adam`; `reduce-overhead` (HIP graphs) is
  slower there (10.7). Rewriting MIOpen's small convolutions (`DEEPCW_FAST_CONV=1`, off by
  default) gave no gain in the step; see [rocm_speed_plan.md](rocm_speed_plan.md).
- **Farnsworth spacing** blurs character and word gaps. A 20% share up to 2.5× made the
  model run words together; 5% up to 1.8× is used now.
- **The teacher does not hear overlaps the student hears.** In pileup scenes the teacher
  gets the wanted station alone. Where two stations cannot be separated even in principle,
  that target asks the impossible; `--zb-no-kd` and the 10 Hz / 3 dB mask address it.
- **Throughput** is often bound by CPU data generation: watch it/s and raise `--workers`.
  The channel view's FIR now runs through the FFT and the keying envelope is built a word
  at a time (2026-12-15): a batch of the S3 mix took 2.06 s in one process before and
  0.80 s after, with the same clips (same draws; audio within 1e-11).

## 10. Proposing a new model

Bring the four numbers: strong-signal CER (must be 0), W1AW noise-free and −10 dB, the
synthetic −12 / −15 dB CER, and the demo QSO/h (Pileup 10 and 3 callers at 30 seeds, Single
at 60) against H0b run with the same binary; for a CoreS3 model, the QSO and CQ corpora against
S1b with the device's front end. Results and the history of what was
tried are collected in [results.md](results.md).
