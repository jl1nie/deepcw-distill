# deepcw-distill

[日本語](README.ja.md)

A small, streaming CW (Morse) decoder distilled from
[DeepCW](https://github.com/e04/deepcw-engine), and **DistillCW**, a desktop CW skimmer
built on it for DX pileups.

- **The model** (st96la_c) decodes as the audio arrives, 0.48 s at a time, and is a quarter
  of DeepCW's size. It reads strong signals without error, and makes fewer errors than
  DeepCW on weak signals and in pileups.
- **The app**, DistillCW, decodes every CW signal in the receiver's passband at once
  (Skimmer) or follows one station (Single), and its picker suggests whom to work in a
  pileup. Windows and macOS builds are ready to download; on Linux, build it from source.
  It also runs in a web browser, with nothing to install: [the web version](https://jl1nie.github.io/deepcw-distill/).

## Results

Simulated 10-minute DX pileups, worked automatically from nothing but what the decoder
copied (QSOs an hour; mean of 30 runs, 60 for Single):

| Decoder | Pileup, 10 callers at once | Single, a few callers |
|---|---|---|
| Ideal (copies every call perfectly) | 278 | 139 |
| Realistic ceiling (cannot separate calls within 10 Hz and 3 dB, like the ear) | 269 | 134 |
| **DistillCW** | **175** (65% of the ceiling) | **120** (89%) |
| DeepCW's own decoder in the same app | 55 | 38 |

No QSO was logged with a wrong call. The model itself, against DeepCW:

| | st96la_c | DeepCW |
|---|---|---|
| Parameters | 0.92 M | 3.6 M |
| Delay | up to about 1 s | a 12 s window; characters final after 2–3 s |
| CPU, per second of audio | about 1.6 ms (one thread) | — |
| Errors on strong signals (+20 dB, 300 clips) | 0 | 0 |
| Character error rate at −15 / −16 dB | 14.1% / 27.9% | 18.5% / 45.8% |
| Wanted call read right, 10-station pileup | 83.3% | 66.2% |

How these were measured, and what was tried on the way: [docs/en/results.md](docs/en/results.md)
(in preparation; for now the Japanese notes, [docs/ja/notes.md](docs/ja/notes.md)).

## Where to start

| You want to | Read |
|---|---|
| Decode CW from your receiver | [The app guide](docs/en/app.md): install, connect the radio, Skimmer and Single, the picker, the demo |
| Decode CW on an M5Stack CoreS3, with no PC | [The CoreS3 guide](docs/en/cores3.md): write the firmware, set up Wi-Fi and the IC-705, use it |
| Decode CW in your own program | [Using the model](docs/en/model.md): the I/O contract, the spectrogram, the streaming state, the required reset, examples in Python and Rust |
| Train the model further | [Training](docs/en/training.md): setup, the recipes (st96la_c; H0b and S1b, with what was tried and dropped), flags, how a model is judged |

### Quick start

**App**: download `DistillCW.exe` (Windows) or the `.dmg` (macOS, Apple Silicon) from the
[release](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.2.0), choose
your sound card and press ▶ Start. Try Demo first to watch it work a simulated pileup.
Or open [the web version](https://jl1nie.github.io/deepcw-distill/) (the same engine and model, in the browser).

**Model** (Python, needs only numpy and onnxruntime):

```bash
python scripts/stream_decode.py apps/distillcw/models/model_stream.onnx --wav recording.wav
```

**Command line** (Rust; decodes every station in a recording):

```bash
cd apps/distillcw && cargo run --release -p distillcw-cli -- recording.wav
```

**Training** (a GPU with PyTorch; this trains from scratch, 150,000 steps):

```bash
pip install -r requirements.txt && bash scripts/setup.sh && python scripts/verify_teacher.py
python -m deepcw_distill.train --preset st96la --prosign-tokens --alpha 0.5 --kd-delay 4 --out runs/mine
```

## Downloads

The [DistillCW 0.2.0 release](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.2.0):

| File | What it is |
|---|---|
| `DistillCW.exe` | The app for Windows, runs without installing |
| `DistillCW_<version>_x64-setup.exe` | The app for Windows, installer |
| `DistillCW_<version>_aarch64.dmg` | The app for macOS on Apple Silicon (not notarized: see the app guide) |

The model files are on the [0.1.0 release](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.1.0):

| File | What it is |
|---|---|
| `st96la_c_stream.onnx` + `.json` | The model, streaming version (what DistillCW 0.1.0 uses) |
| `st96la_c.onnx` + `.json` | The model, whole-window version: same inputs and outputs as DeepCW's `model.onnx` |

The streaming model of 0.2.0 (H0) is in this repository, at `apps/distillcw/models/model_stream.onnx`.

## Repository layout

```
apps/distillcw/   the DistillCW app (Rust + Tauri): core engine, distillcw-cli, GUI
deepcw_distill/   training code (PyTorch): model, data, distillation, export
scripts/          checks, streaming reference decoder, demo measurements
docs/en, docs/ja  documentation (English is the original; Japanese is a translation)
```

## Status

- DistillCW 0.2.0 with model H0 (2026-12-18). In the demo, against 0.1.0 on the same seeds,
  it works 20.6 more QSOs an hour in the pileup and 19.8 more in Single mode, about half from
  the picker and half from the model in the pileup ([results.md](docs/en/results.md)).
  DistillCW 0.1.0 (model st96la_c, 2026-12-12) stays on its release page.
- Since 0.2.0 the app embeds H0 (`st120la` with 2 past chunks, trained with
  long clips of several transmissions; [model_family_plan.md](docs/en/model_family_plan.md),
  step 4). It reads continuous audio without the reset after silence; on the simulated QSO
  corpus its CER is 17.8% against 29.9% for the `st120la` it replaces (10 past chunks, with
  the reset), the start of an over that follows another by a few seconds is no longer lost,
  and a tune-up carrier is seldom read as `0` any more. Since 2026-12-17 it is also trained on
  fading, flutter included, so it reads weak faded signals better ([results.md](docs/en/results.md)).
  In the demo it works 181 QSOs an hour against 178 (10 seeds, within noise), with no busted
  QSOs. st96la_c stays in the repository as
  `apps/distillcw/models/st96la_c_stream.onnx`. The tables above are still st96la_c's.
- How the current models (H0b for the app, S1b for the CoreS3) were made, step by step with
  the measurement behind each step, and what was tried and dropped:
  [training.md, sections 4.2 and 4.3](docs/en/training.md#42-h0b-and-s1b-how-the-current-models-were-made).
- Preview: a stand-alone decoder on the M5Stack CoreS3 (ESP32-S3) that copies the station
  tuned on an IC-705 over Wi-Fi ([installation and use](docs/en/cores3.md), design in
  [docs/en/esp32.md](docs/en/esp32.md)).

## License and credits

MIT (see [LICENSE](LICENSE)), for the code and the trained models. The model is distilled
from DeepCW by e04 ([e04/deepcw-engine](https://github.com/e04/deepcw-engine), MIT), which
is not included here and is fetched by `scripts/setup.sh` for training. If you use the
model, please credit both.
