# deepcw-distill

[日本語](README.ja.md)

A small, streaming CW (Morse) decoder distilled from
[DeepCW](https://github.com/e04/deepcw-engine), and **DistillCW**, a desktop CW skimmer
built on it for DX pileups.

- **The model** (H0b, in DistillCW 0.2.0 to 0.4.1) decodes as the audio arrives, 0.48 s at a time,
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
our last element (0.3 s here); callers start 0.4-1.5 s after we stop, as on recordings of real
pileups (QSOs an hour; mean of 30 runs, 60 for Single; 2026-12-19):

| Decoder | Pileup, 10 callers at once | Single, a few callers |
|---|---|---|
| Ideal (copies every call perfectly, at once) | 274 | 137 |
| A modelled human operator (hears by SNR, cannot separate calls within 40 Hz and 6 dB, misreads now and then) | 197 | 129 |
| **DistillCW 0.3.0** (H0b) | **176** (64% of the ideal, 89% of the human) | **123** (89%, 95%) |
| DistillCW 0.1.0 (st96la_c and its picker) | 158 | 97 |
| DeepCW's own decoder in the same app (0.1.0's demo, the band heard while we sent) | 55 | 38 |

DistillCW 0.3.0 logged one QSO with a wrong call in 60 Single runs, none in the pileup. Keep
the break-in delay short: a caller who starts before our receiver is back loses his first
dot or two, the letter left is another (JJ5WB copied as OJ5WB), and the QSO is logged with the
wrong call, by the app or by ear. (0.2.0's 182 and 124 were measured with the band heard
while we sent.) The human model's assumptions, and how far its result moves with them
(151–246 in the pileup), are in [results.md](docs/en/results.md). The model itself, against DeepCW:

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
| Skim a whole contest band from a SpyServer | [The contest skimmer](docs/en/app.md#11-the-contest-skimmer-command-line): spots to your logger over telnet; a stand-in server with a synthetic ALL JA band to try it |
| Decode CW on an M5Stack CoreS3, with no PC | [The CoreS3 guide](docs/en/cores3.md): write the firmware, set up Wi-Fi and the IC-705, use it |
| Decode CW in your own program | [Using the model](docs/en/model.md): the I/O contract, the spectrogram, the streaming state, the reset some models need, examples in Python and Rust |
| Build the decoder into a logger or another real-time program | [Integration](docs/en/integration.md): which way in (telnet spots, the C API, Rust, the bare model), where the delay comes from and the peek, transmitting, CPU and threads, trusting a copy, what mattered in run and S&P |
| Train the model further | [Training](docs/en/training.md): setup, the recipes (st96la_c; H0b and S1b, with what was tried and dropped), flags, how a model is judged |

### Quick start

**App**: download `DistillCW.exe` (Windows) or the `.dmg` (macOS, Apple Silicon) from the
[release](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.4.1), choose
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

The [DistillCW 0.4.2 release](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.4.2):

| File | What it is |
|---|---|
| `DistillCW.exe` | The app for Windows, runs without installing |
| `DistillCW_<version>_x64-setup.exe` | The app for Windows, installer |
| `DistillCW_<version>_aarch64.dmg` | The app for macOS on Apple Silicon (not notarized: see the app guide) |
| `distillcw-skim-<version>-windows-x64.zip`, `-macos-aarch64.tar.gz` | The contest skimmer (command line) and the stand-in SpyServer to try it |
| `distillcw-capi-<version>-windows-x64.zip`, `-macos-aarch64.tar.gz` | The C API for loggers: the receiver as a library (`distillcw.dll` / `libdistillcw.dylib`, and static), `distillcw.h` and an example ([integration](docs/en/integration.md)) |
| `h0b_stream.onnx` + `.json` | The model, streaming version, for ONNX Runtime (in this repository as `apps/distillcw/models/model_stream.onnx`; the apps run the same checkpoint's `models/s3/h0/h0.dcwt` in int8) |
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

- DistillCW 0.4.2 (2026-12-22), same model. New: a C API for loggers and a guide to building
  the decoder into one ([integration](docs/en/integration.md)); a search-and-pounce demo with
  the decoder's peek (a runner's last characters 0.2 s after he stops): we arrive from a spot,
  anywhere in his CQ-QSO cycle, and zero-beat him; working alone, the decoder finds him by his
  call and zero-beats him itself. On x86 the contest skimmer is 2.5 times
  as fast as 0.4.1: five minutes of the synthetic ALL JA band in 26 s on 9 threads of a Ryzen 7
  3700X (0.4.0: 112 s), 30 s without AVX2 (the Atoms without it had been slower than 0.4.0),
  with the same spots. It now takes half the CPUs by default and never all of them, so a logger
  on the same PC keeps running ([results](docs/en/results.md)).
- DistillCW 0.4.1 (2026-12-21), same model, now run in int8 in pure Rust by every program:
  no ONNX Runtime, the app's program 16.6 MB instead of 43.7 MB, the same demo QSOs and spots
  as before. The contest skimmer is 5 times as fast as 0.4.0's (SIMD lanes, then int8): five
  minutes of the synthetic ALL JA band in 31-34 s on 9 threads, the int8 products in AVX2 on x86
  CPUs that have it ([results](docs/en/results.md)).
- DistillCW 0.4.0 (2026-12-21), same model. Strong stations (+20 dB and up) are copied right:
  the app had taken a station keying over a quarter of the time for the receiver's passband and
  its word gaps for our own transmission. New: `distillcw-skim`, a contest skimmer for the whole
  40 m band from a SpyServer, spots to a logger over telnet, and `distillcw-fake-spyserver`, a
  synthetic ALL JA band to try it; on five minutes of that band every runner was spotted
  (89 of 89), 4 of 376 spots busted ([results](docs/en/results.md)).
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
