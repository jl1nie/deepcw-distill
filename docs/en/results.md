# Results

[日本語](../ja/results.md)

Where the models stand now. How each step got here is in
[model_family_plan.md](model_family_plan.md) (2026-12-17 on) and, before that, in the Japanese
notes ([docs/ja/notes.md](../ja/notes.md)); a full history is in preparation.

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

### CER by corpus

| Corpus | old app | s3L2 | **H0** | s3d96 | **S1** |
|---|---|---|---|---|---|
| Strong (≥ 10 dB, 104 transmissions) | 36.2 | 6.9 | **0.1** | 9.2 | **0.1** |
| Start of an over after noise (120) | 30.0 | 4.1 | **0.0** | 4.9 | **0.0** |
| QSO (386) | 30.2 | 18.5 | **17.8** | 20.2 | **20.0** |
| QSO partner calls right, of 621 | 358 | 435 | **446** | 414 | **428** |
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
  with QSO −2.3 and fading as B. Strong signals come first, so the CoreS3 keeps S1.
- **Adopted:** H0's B is the app's model (`models/s3/h0`, `apps/distillcw/models`); demo 180.6
  QSO/h against 178.2 (paired +2.4, −9.6 to +15.0), 0 busted.
