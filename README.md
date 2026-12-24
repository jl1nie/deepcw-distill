# deepcw-distill

[日本語](README.ja.md)

A small, streaming CW (Morse) decoder distilled from
[DeepCW](https://github.com/e04/deepcw-engine), and the programs built on it. The model, H0b,
is about a quarter of DeepCW's size, decodes as the audio arrives (characters about 1 s behind,
0.2 s with the peek), reads strong signals almost without error and makes fewer errors than
DeepCW on weak signals and in pileups. Every program runs it in int8 in pure Rust, on a PC, in
a web browser or on a microcontroller.

The decoder is the learnt model. The picker that suggests whom to work, and the demo's
operator, are rules written by hand on top of what the decoder copies: they learn nothing.

## What is here

| | What it does | Guide |
|---|---|---|
| **DistillCW**, the app (Windows, macOS; Linux from source; [web version](https://jl1nie.github.io/deepcw-distill/)) | Decodes every CW signal in the receiver's passband at once (Skimmer) or follows one station (Single); its picker suggests whom to work in a pileup. A demo works a simulated DX pileup, a contest run, or search and pounce against other callers, from nothing but what the decoder copies | [app.md](docs/en/app.md) |
| **distillcw-skim**, the contest skimmer (command line) | Decodes a whole 40 m CW band from a SpyServer and sends spots to your logger over telnet, as CW Skimmer Server does; a stand-in server plays a synthetic ALL JA contest to try it | [app.md, section 11](docs/en/app.md#11-the-contest-skimmer-command-line) |
| **The C API and the Rust crate** | The receiver as a library for a logger or another real-time program (`distillcw.dll` / `libdistillcw.dylib`, `distillcw.h`) | [integration.md](docs/en/integration.md) |
| **The model** (ONNX and `.dcwt`) | The decoder alone, for your own program: the I/O contract, the spectrogram, the streaming state | [model.md](docs/en/model.md) |
| **The CoreS3 decoder** (preview) | A smaller model of the same family (S1b) on an M5Stack CoreS3: copies the station tuned on an IC-705 over Wi-Fi, with no PC | [cores3.md](docs/en/cores3.md) |
| **Training** | Distilling and fine-tuning the models (PyTorch, one GPU) | [training.md](docs/en/training.md) |

## Results

Every figure is from a simulation or a synthetic band, measured as described in
[results.md](docs/en/results.md); the demos work only from what the decoder copied.

| | DistillCW | For comparison |
|---|---|---|
| DX pileup, 10 callers at once, callers who do not spread out on AGN? (QSOs an hour, 30 runs of 10 minutes) | **134** | a modelled human operator 133; a perfect decoder 251 |
| Single, a few callers (60 runs) | **115** | human 110; perfect 141 |
| A run in the ARRL DX CW from Japan, three other JA stations running nearby (valid QSOs an hour, 60 runs) | **121** | human 123; perfect 179 |
| Search and pounce on a 40 m band of 60 W/VE runners, each with 1-5 other JA callers, 15 JA runners and 1-2 more runners within 250 Hz (120 runs) | **55** with the peek | human 65; perfect 89 (30 runs) |
| Contest skimmer, 5 minutes of a synthetic ALL JA 40 m band | **89 of 89** runners spotted, 4 of 376 spots busted | |
| Its speed on a Ryzen 7 3700X, 9 threads | **26 s** for the 5 minutes (11 times real time) | 0.4.0: 112 s |

The demo figures are DistillCW 0.4.3's (2026-12-23; our receiver is muted while we send, as on
a rig; the human model hears what the app hears and follows the same rules), the skimmer's
0.4.2's. Under the earlier, easier conditions DeepCW's own decoder worked 55 QSOs an hour in
the pileup and 38 in Single, against DistillCW's 176 and 123 (0.3.0). The model itself against DeepCW, one 12 s
window per clip (2026-12-18):

| | H0b | DeepCW |
|---|---|---|
| Parameters | 0.96 M | 3.6 M |
| Delay | up to about 1 s (0.48 s chunks, one of look-ahead) | a 12 s window; characters final after 2–3 s |
| CPU, one decoder | about 1.5 ms per second of audio | — |
| Strong signals (+20 dB, 300 clips), clips misread | 1 (one letter dropped) | 0 |
| Character error rate at −15 / −16 dB | 14.0% / 26.1% | 19.7% / 42.3% |
| Wanted call read right, 3 / 6 / 10-station pileup | 93.7 / 87.5 / 76.0% | 72.6 / 78.1 / 59.4% |

## Quick start

**App**: download `DistillCW.exe` (Windows) or the `.dmg` (macOS, Apple Silicon) from the
[latest release](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.4.3),
choose your sound card and press ▶ Start. Try Demo first to watch it work a simulated pileup.
Or open [the web version](https://jl1nie.github.io/deepcw-distill/): the same engine and model,
in the browser.

**Contest skimmer**: unpack `distillcw-skim-<version>-…` from the release and run

```bash
distillcw-fake-spyserver                                    # a synthetic ALL JA band, to try it
distillcw-skim --spyserver 127.0.0.1:5555 --call YOURCALL   # in another terminal; spots on telnet port 7300
```

**Command line** (Rust; decodes every station in a recording):

```bash
cd apps/distillcw && cargo run --release -p distillcw-cli -- recording.wav
```

**Model** (Python, needs only numpy and onnxruntime; `h0b_stream.onnx` is on the release page):

```bash
python scripts/stream_decode.py apps/distillcw/models/model_stream.onnx --wav recording.wav
```

**Training**: a GPU with PyTorch; [training.md](docs/en/training.md) has the setup and the
exact commands that made H0b (`models/s3/h0/cmd.sh`).

## Downloads

The [DistillCW 0.4.3 release](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.4.3):

| File | What it is |
|---|---|
| `DistillCW.exe` | The app for Windows, runs without installing |
| `DistillCW_<version>_x64-setup.exe` | The app for Windows, installer |
| `DistillCW_<version>_aarch64.dmg` | The app for macOS on Apple Silicon (not notarized: see the app guide) |
| `distillcw-skim-<version>-windows-x64.zip`, `-macos-aarch64.tar.gz` | The contest skimmer (command line) and the stand-in SpyServer to try it |
| `distillcw-capi-<version>-windows-x64.zip`, `-macos-aarch64.tar.gz` | The C API for loggers: the receiver as a library (`distillcw.dll` / `libdistillcw.dylib`, and static), `distillcw.h` and an example ([integration](docs/en/integration.md)) |
| `h0b_stream.onnx` + `.json` | The model, streaming version, for ONNX Runtime (in this repository as `apps/distillcw/models/model_stream.onnx`; the programs run the same checkpoint's `models/s3/h0/h0.dcwt` in int8) |
| `h0b.onnx` + `.json` | The model, whole-window version: same inputs and outputs as DeepCW's `model.onnx` |

0.1.0's model, st96la_c, is on the [0.1.0 release](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.1.0)
(`st96la_c_stream.onnx`, `st96la_c.onnx`). The CoreS3 firmware is on its own
[release](https://github.com/jl1nie/deepcw-distill/releases/tag/cores3-v0.2.0). What changed
in each version: [CHANGELOG.md](CHANGELOG.md).

## Repository layout

```
apps/distillcw/     DistillCW (Rust, its own Cargo workspace)
  core/             the engine: decoder, channels, skimmer, picker, the demos' simulated band
  cli/              distillcw-cli: decode a WAV or IQ file, run the demos from the command line
  skim/             distillcw-skim, the contest skimmer, and distillcw-fake-spyserver
  capi/             the C API (libdistillcw, distillcw.h)
  gui/              the app (Tauri 2 + Svelte 5); web/ is its WebAssembly engine
embedded/           the CoreS3 decoder: tiny (the no_std model, also used by the apps),
                    icom (the IC-705 network client), cores3 (the firmware)
models/s3/          the current models' checkpoints, .dcwt and ONNX, with the commands that made them
deepcw_distill/     training (PyTorch): model, data, distillation, export
scripts/            checks, the Python streaming reference decoder, measurements
docs/en, docs/ja    documentation (English is the original; Japanese is a translation)
```

## Status

The current version is DistillCW 0.4.3 (2026-12-23): the demo closer to a real band (other
runners nearby, callers who do not spread out on AGN?, dupes, search and pounce among 60
runners on 40 m) and the web version's sound in Firefox and on iPhone. 0.4.2 brought a C API for
loggers and the contest skimmer 2.5 times as fast on x86. The model has been H0b since 0.2.0. Every release, and how the models were made:
[CHANGELOG.md](CHANGELOG.md) and [training.md, section 4.2](docs/en/training.md#42-h0b-and-s1b-how-the-current-models-were-made).

## License and credits

MIT (see [LICENSE](LICENSE)), for the code and the trained models. The model is distilled
from DeepCW by e04 ([e04/deepcw-engine](https://github.com/e04/deepcw-engine), MIT), which
is not included here and is fetched by `scripts/setup.sh` for training. If you use the
model, please credit both.
