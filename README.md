# deepcw-distill

[日本語](README.ja.md)

A small, streaming CW (Morse) decoder distilled from
[DeepCW](https://github.com/e04/deepcw-engine), and **DistillCW**, a desktop CW skimmer
built on it.

- **The model** (st96la_c): about 0.92 M parameters, a quarter of DeepCW's size. It decodes
  as the audio arrives, 0.48 s at a time, with at most about 1 s of delay, and needs about
  1.6 ms of one CPU core per second of audio. It reads strong signals without error and
  makes fewer errors than DeepCW on weak signals (around −15 dB) and in pileups.
- **The app**, DistillCW: decodes every CW signal in the receiver's passband at once
  (skimmer), or follows one station (single). It runs on Windows, macOS and Linux, and its
  picker suggests which caller to work in a pileup.

| In a simulated 10-minute DX pileup (QSOs an hour) | Pileup, 10 callers at once | Single decoder, a few callers |
|---|---|---|
| Ideal decoder (copies every call perfectly) | 278 | 139 |
| Realistic ceiling (cannot read calls overlapped within 10 Hz and 3 dB) | 269 | 134 |
| **DistillCW** | **175** | **120** |
| DeepCW's own decoder in the same app | 55 | 38 |

No QSO was logged with a wrong call in these runs. How this was measured:
[docs/en/results.md](docs/en/results.md) (in preparation; for now see the Japanese notes
in [docs/ja/notes.md](docs/ja/notes.md)).

## Where to start

| You want to | Read |
|---|---|
| Decode CW from your receiver with the app | [docs/en/app.md](docs/en/app.md) |
| Use the model in your own program | [docs/en/model.md](docs/en/model.md) (in preparation) |
| Train the model further, or train a new one | [docs/en/training.md](docs/en/training.md) (in preparation) |

## Downloads

The [DistillCW release](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.1.0) has:

| File | What it is |
|---|---|
| `DistillCW.exe` | The app for Windows, runs without installing |
| `DistillCW_<version>_x64-setup.exe` | The app for Windows, installer |
| `DistillCW_<version>_aarch64.dmg` | The app for macOS on Apple Silicon |
| `st96la_c_stream.onnx` + `.json` | The model, streaming version (what the app uses) |
| `st96la_c.onnx` + `.json` | The model, whole-window version: same inputs and outputs as DeepCW's `model.onnx` |

The streaming model is also in this repository, at `apps/distillcw/models/model_stream.onnx`.

## Repository layout

```
apps/distillcw/   the DistillCW app (Rust + Tauri): core engine, distillcw-cli, GUI
deepcw_distill/   training code (PyTorch): model, data, distillation, export
scripts/          checks, streaming reference decoder, demo measurements
docs/en, docs/ja  documentation (English is the original; Japanese is a translation)
```

## License

MIT (see [LICENSE](LICENSE)): the code and the trained models. The teacher, DeepCW
([e04/deepcw-engine](https://github.com/e04/deepcw-engine)), is MIT licensed as well; it is
not included here and is fetched by `scripts/setup.sh` for training.
