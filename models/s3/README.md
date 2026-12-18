# The S3 models (CoreS3, SOTA/POTA activation)

Two streaming students for the CoreS3 (`embedded/cores3`), both st*la layouts with 2 past chunks
(stacked context 7.4 s or less, so no idle reset is needed: `Config::idle_reset_s`). Kept in git so
training can go on on another machine (2026-12-16).

| Folder | Model | Params | Weights |
|---|---|---|---|
| `s3L2/` | st120la, `--left-chunks 2` | 0.96 M | `best.pt` = step 14k of 50k (chosen by strong-signal CER), `last.pt` = step 50k with optimizer state |
| `s3d96/` | st96x4 (width 96, 4 layers, 2 past chunks) | 0.63 M | `best.pt` = step 110k of 150k, `last.pt` = step 150k with optimizer state |
| `h0/` | `s3L2` + 10k steps with `--long-frac 0.3` (step 6k), + 4k with `--long-carrier 0.5`: the app's model since 2026-12-17 | 0.96 M | `best.pt` = the EMA of the last 4k run's end, `last.pt` = its state |
| `s1/` | `s3d96` + 10k steps with `--long-frac 0.3`, + 4k with `--long-carrier 0.5`: the CoreS3's model until 2026-12-18 | 0.63 M | `best.pt` = the EMA of the last 4k run's end (the first run's `best.pt`, step 2k, missed the CQ bar), `last.pt` = its state |
| `s1b/` | `s1` + 4k steps with fading and flutter in the long clips (S1's B, `runs/train_flt.sh`), BatchNorm statistics re-estimated for the EMA weights (`scripts/bn_recal.py --mix s3`): the CoreS3's model since 2026-12-18 | 0.63 M | `best.pt` = the re-estimated EMA of step 4k, `last.pt` = the 4k run's state (`cmd.sh`) |

`h0` and `s1` are from `docs/en/model_family_plan.md` step 4: the long clips removed the loss of
an over's start a few seconds after another over (strong corpus 248 → 4 and 331 → 7 errors),
with the QSO and CQ corpora unchanged within ±1 point. S1 with the CoreS3's front end
(`--reset 0 --rx-pitch --lead-relock --strongest --accumulate`) against `s3d96`: CQ +0.3
(−0.3, +0.8), QSO −0.3 (−0.7, +0.1); still worse under −5 dB in the CQ corpus (+2.4, 9 characters).

Each folder also holds the CoreS3 blob (`.dcwt`, from `best.pt`, `scripts/export_tiny.py`), the
streaming ONNX with its metadata (`deepcw_distill.export`), `config.json` and `cmd.sh` (how it was
trained). Both were trained on the training scenes before callers sent their call once.

## Results (2026-12-16, host, int8 path, `--reset 0 --rx-pitch`)

| Corpus | s3L2 | s3d96 | Difference (95% interval) |
|---|---|---|---|
| `data/wifi_cq` (40 CQ scenes, 325 transmissions) | 15.2% CER, 142/212 calls | 15.0%, 142/212 | −0.2 (−1.2, +0.7) |
| `data/wifi_qso` (100 QSO scenes, 386 transmissions) | 18.1%, 448/621 | 18.2%, 438/621 | +0.1 (−0.7, +0.8) |

On the CoreS3 (CQ corpus, first 5 minutes): a model step takes 316 ms (s3L2) or 251 ms
(s3d96); core 0 is 16–35% or 29–44% idle; the decoder fell over 0.8 s behind for 29–31 s in
all (3.0–3.9 s at most) or 19 s (2.9 s). s3d96 was the one flashed until 2026-12-17; `s1` is now (`docs/en/esp32.md`, stage 4, the model S1).

## Fine-tuned on the new scenes: no gain (2026-12-16)

`finetune.sh d96` (50k steps from `s3d96/best.pt` on the scenes where callers send once) chose
step 2000 as best; scored with the CoreS3's front end (`--rx-pitch --lead-relock --strongest
--accumulate`) neither it nor the final weights beat `s3d96` (CQ 14.7% and 14.6% against 14.2%,
QSO 19.2% and 19.7% against 19.2%, all within the intervals). `s3d96` stays.

## Going on

`bash models/s3/finetune.sh` trains both again for 50k steps from `best.pt` on the current
training scenes (`runs/s3_d96_ft`, `runs/s3_L2_ft`). Then, for each:

```bash
python scripts/export_tiny.py runs/s3_d96_ft/best.pt --out export/s3d96_ft.dcwt
DECODE_STREAM=embedded/target/release/examples/decode_stream \
  python scripts/decode_parallel.py data/wifi_cq export/s3d96_ft.dcwt data/wifi_cq/host_s3d96_ft.log -- --reset 0 --rx-pitch
python scripts/compare_models.py data/wifi_cq host_s3d96_best host_s3d96_ft
```

(the same for `data/wifi_qso`; the corpora are made with `scripts/make_wifi_eval.py`, see
`scripts/eval_wifi_model.sh`). `best.pt` is chosen by strong-signal CER and has picked early steps
before (s3L2: 14k of 50k): score the final EMA weights too.
