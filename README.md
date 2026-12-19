# deepcw-distill

[日本語](README.ja.md)

A small, streaming CW (Morse) decoder distilled from
[DeepCW](https://github.com/e04/deepcw-engine), and **DistillCW**, a desktop CW skimmer
built on it for DX pileups.

- **The model** (H0b, in DistillCW 0.2.0 and 0.3.0) decodes as the audio arrives, 0.48 s at a time,
  and is about a quarter of DeepCW's size. It reads strong signals almost without error, and
  makes fewer errors than DeepCW on weak signals and in pileups.
- **The app**, DistillCW, decodes every CW signal in the receiver's passband at once
  (Skimmer) or follows one station (Single), and its picker suggests whom to work in a
  pileup. Windows and macOS builds are ready to download; on Linux, build it from source.
  It also runs in a web browser, with nothing to install: [the web version](https://jl1nie.github.io/deepcw-distill/).
- **The CoreS3 decoder** (preview) runs a smaller model of the same family (S1b) on an
  M5Stack CoreS3 and copies the station tuned on an IC-705 over Wi-Fi, with no PC.

## Results

Simulated 10-minute DX pileups, worked automatically from nothing but what the decoder
copied. As on a real rig, our receiver is muted while we send, until the break-in delay after
our last element (QSOs an hour; mean of 30 runs, 60 for Single; QSOs logged with a wrong call
in brackets; 2026-12-19):

| Decoder | Pileup (10 callers at once), break-in 0.2 s | 0.5 s | Single (a few callers), 0.2 s | 0.5 s |
|---|---|---|---|---|
| Ideal (copies every call perfectly, at once) | 277 | 255 | 134 | 132 |
| A modelled human operator (hears by SNR, cannot separate calls within 40 Hz and 6 dB, misreads now and then) | 197 (1) | 180 (1) | 131 | 124 (3) |
| **DistillCW 0.3.0** (H0b) | **175** (63% of the ideal, 89% of the human) | **149** (7) | **121** (90%, 93%) | **109** (6) |
| DistillCW 0.1.0 (st96la_c and its picker) | 165 | 138 (2) | 101 (2) | 89 (11) |
| DeepCW's own decoder in the same app (0.1.0's demo, the band heard while we sent) | 55 | | 38 | |

With a break-in delay of 0.5 s, a caller who answers within half a second loses his first
dot or two to our muted receiver, and the letter left is another (JJ5WB copied as OJ5WB);
his correction starts as early and is clipped the same way, so the QSO is logged with the
wrong call. No decoder can hear what the receiver did not pass: for pileups, shorten the
break-in delay. (0.2.0's 182 and 124 were measured with the band heard while we sent.) The
human model's assumptions, and how far its result moves with them (151–246 in the pileup),
are in [results.md](docs/en/results.md). The model itself, against DeepCW:

| | H0b (0.2.0) | st96la_c (0.1.0) | DeepCW |
|---|---|---|---|
| Parameters | 0.96 M | 0.92 M | 3.6 M |
| Delay | up to about 1 s | up to about 1 s | a 12 s window; characters final after 2–3 s |
| Streaming state | 42,000 values (167 KB) | 197,000 values (786 KB) | — |
| CPU, per second of audio | about 1.5 ms (one thread) | about 1.9 ms | — |
| Strong signals (+20 dB, 300 clips), clips misread | 1 (one letter dropped) | 0 | 0 |
| Character error rate at −15 / −16 dB | 14.0% / 26.1% | 16.0% / 27.2% | 19.7% / 42.3% |
| Wanted call read right, 3 / 6 / 10-station pileup | 93.7 / 87.5 / 76.0% | 88.4 / 82.3 / 77.1% | 72.6 / 78.1 / 59.4% |

All three measured the same day with the same code, one 12 s window per clip; in the pileup
each model reads through a 50 Hz channel filter. With one strong wanted station in a pileup,
H0b reads the call right in 95.8% of the clips and st96la_c in 99.0% (3 clips of 96). How these
were measured, and what was tried on the way: [docs/en/results.md](docs/en/results.md).

## Where to start

| You want to | Read |
|---|---|
| Decode CW from your receiver | [The app guide](docs/en/app.md): install, connect the radio, Skimmer and Single, the picker, the demo |
| Decode CW on an M5Stack CoreS3, with no PC | [The CoreS3 guide](docs/en/cores3.md): write the firmware, set up Wi-Fi and the IC-705, use it |
| Decode CW in your own program | [Using the model](docs/en/model.md): the I/O contract, the spectrogram, the streaming state, the reset some models need, examples in Python and Rust |
| Train the model further | [Training](docs/en/training.md): setup, the recipes (st96la_c; H0b and S1b, with what was tried and dropped), flags, how a model is judged |

### Quick start

**App**: download `DistillCW.exe` (Windows) or the `.dmg` (macOS, Apple Silicon) from the
[release](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.3.0), choose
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

The [DistillCW 0.3.0 release](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.3.0):

| File | What it is |
|---|---|
| `DistillCW.exe` | The app for Windows, runs without installing |
| `DistillCW_<version>_x64-setup.exe` | The app for Windows, installer |
| `DistillCW_<version>_aarch64.dmg` | The app for macOS on Apple Silicon (not notarized: see the app guide) |
| `h0b_stream.onnx` + `.json` | The model, streaming version (what the app uses; also in this repository as `apps/distillcw/models/model_stream.onnx`) |
| `h0b.onnx` + `.json` | The model, whole-window version: same inputs and outputs as DeepCW's `model.onnx` |

0.1.0's model, st96la_c, is on the [0.1.0 release](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.1.0)
(`st96la_c_stream.onnx`, `st96la_c.onnx`). The CoreS3 firmware is on its own
[release](https://github.com/jl1nie/deepcw-distill/releases/tag/cores3-v0.2.0).

## Repository layout

```
apps/distillcw/   the DistillCW app (Rust + Tauri): core engine, distillcw-cli, GUI
deepcw_distill/   training code (PyTorch): model, data, distillation, export
scripts/          checks, streaming reference decoder, demo measurements
docs/en, docs/ja  documentation (English is the original; Japanese is a translation)
```

## Status

- DistillCW 0.3.0 (2026-12-19), same model. The app tells our own transmission from the
  receiver's passband falling 40 dB (the IC-705's network audio is silent while it sends) and
  plays the band's noise to its decoders in the gap, so the band's return is not read as a
  character. The demo mutes our receiver until the break-in delay after we send, as a rig
  does, so its QSO rates are lower than 0.2.0's and depend on that delay (table above). The
  CoreS3 firmware 0.2.0 copies both sides of a QSO within 100 Hz of where it is tuned, and
  the first caller after our CQ, without a tap.
- DistillCW 0.2.0 with model H0b (2026-12-18). In the demo, against 0.1.0 on the same seeds,
  it works 20.6 more QSOs an hour in the pileup and 19.8 more in Single mode, about half from
  the picker and half from the model in the pileup ([results.md](docs/en/results.md)).
  DistillCW 0.1.0 (model st96la_c, 2026-12-12) stays on its release page.
- H0b is `st120la` with 2 past chunks, trained on long clips of several transmissions, then on
  carriers and on fading with flutter. It reads continuous audio without the reset after
  silence (on the simulated QSO corpus 17.8% CER against 29.9% for the app's earlier
  `st120la`, which needed the reset), no longer loses the start of an over that follows
  another by a few seconds, seldom reads a tune-up carrier as `0`, and reads weak faded
  signals better. st96la_c stays in the repository as
  `apps/distillcw/models/st96la_c_stream.onnx`.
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
