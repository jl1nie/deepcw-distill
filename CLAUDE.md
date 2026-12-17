# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Knowledge distillation of the DeepCW CW/Morse decoder (Conformer-CTC, ~3.6M params, from `e04/deepcw-engine`, MIT) into smaller students. The hard constraint: **every student keeps the teacher's I/O contract** — `spectrogram [B,1,T,65]` → `log_probs [B,(T-1)//2+1,42]`, CTC blank = 41 — so exported ONNX files are drop-in replacements in deepcw-engine / Wifi Rig CTRL. Documentation: `README.md` (English entry) / `README.ja.md`, and per-reader guides in `docs/en/` (the original) with Japanese translations in `docs/ja/`: `app.md` (app users), `model.md` (using the model in other programs), `training.md` (training), `results.md` (measurements and history). Until those are written, the former Japanese README with the plan, presets, results and flags is `docs/ja/notes.md`. Change the English text first, then the Japanese translation (each says which English version it follows); keep them updated when results or flags change.

## Working rule: hypothesis before measurement

Avoid reaching for measurements (training runs, benchmarks, full checks) before thinking. First
write down the hypothesis and the specific points that would confirm or refute it, and settle
what can be settled by reading: the code, and the artifacts already on disk (Inductor's kernel
cache in `/tmp/torchinductor_$USER`, ONNX graphs, logs, `runs/*/log.jsonl`). Measure only what
reading cannot settle, at the smallest scale that settles it (one module compiled, not a
training run). When a cause is found, look for the same structure elsewhere in the code before
measuring again. Before speed work, bound the possible gain (e.g. the CPU time per step caps
any GPU-side speed-up) and drop the work if the bound does not justify it.

## Setup and commands

PyTorch is installed separately (ROCm build for the RX 7900 XTX; device name is still `cuda`), then `pip install -r requirements.txt`. The teacher is not committed: `bash scripts/setup.sh` clones deepcw-engine into `third_party/` (gitignored, as are `runs/`, `export/`, `*.pt`, `*.onnx`).

There is no unit-test suite or linter config. Correctness checks are scripts:

```bash
python scripts/verify_teacher.py                        # PyTorch teacher == ONNX Runtime across SNRs
python scripts/check_streaming.py [--preset st96 | --checkpoint runs/x/best.pt]   # chunked == full-sequence
python scripts/stream_decode.py export/st96_stream.onnx --synthetic 80 --snr -12  # end-to-end streaming ref
```

Main entry points (all `python -m deepcw_distill.<mod>`):

```bash
python -m deepcw_distill.train --preset s128x6 --out runs/s128x6          # see parse_args for all flags
python -m deepcw_distill.train --preset svd32 --out runs/svd32 --lr 3e-4 --warmup 1000 --steps 30000
python -m deepcw_distill.train --preset st96 --out runs/st96 --alpha 0.5 --kd-delay 4
python -m deepcw_distill.export runs/s128x6/best.pt --out export/s128x6.onnx --int8
python -m deepcw_distill.evaluate third_party/deepcw-engine/model.onnx export/s128x6.onnx   # CPU SNR sweep
```

For a quick smoke run on CPU: `--device cpu --steps 30 --workers 0 --eval-every 30 --eval-clips 4`.

## Architecture

- **One model class for everything.** `model.py: ConformerCTC(ModelConfig)` builds the teacher, scratch students, SVD low-rank students and streaming students. Variants are config flags (`rank`, `causal`, `frontend_norm`, `pos`, `chunk`/`left_chunks`, `attn_left`/`attn_right`, `frontend_act_scales`), selected via `make_config(preset)`: `teacher`, `svdR` (parsed from the name, R = rank), or a `PRESETS` entry. A new student variant should normally be a new config field + preset, not a new class.
- **Teacher** (`teacher.py`): ONNX initializers are mapped into a `ConformerCTC` state dict. Frontend int8 QDQ is reproduced with uint8 fake-quant (`0..255*scale`) using scales read from the ONNX; `conv_norm="none"` because BN was folded into the depthwise conv at export. Any change to `model.py` module structure or parameter names must keep this mapping working — re-run `verify_teacher.py`.
- **SVD students** (`svd_init.py`): teacher layout, every encoder projection factorised `W ≈ B·A` and initialised by truncated SVD; other weights copied; frontend runs float (no fake-quant) so gradients flow.
- **Features** (`features.py`) must bit-match deepcw-engine's reference preprocessing (3200 Hz, STFT 256/48 reflect-padded, bins 400–1200 Hz, per-clip `noise_q90_log1p` normalisation). It runs on GPU inside the training loop; data workers only produce raw audio.
- **Data** (`synth.py`, `data.py`): synthetic labelled CW generated on the fly by `CWBatches` (an `IterableDataset` yielding whole batches; one clip duration per batch). Optional unlabelled real `.wav` via `--real-dir` (KL only, NaN SNR). `fixed_eval_set` is the deterministic eval set. Vocabulary/`BLANK` live in `synth.py`.
- **Training** (`train.py`): `L = α·CTC + (1−α)·τ²·KL(teacher_τ ‖ student_τ)` per frame; works because student output stride equals the teacher's (frames align 1:1, optionally shifted by `--kd-delay`). EMA weights are evaluated every `--eval-every` steps; `last.pt` holds full training state, `best.pt` holds only `ema` + `config` (that is what `export.load_checkpoint` reads).
- **Streaming** (`streaming.py`): `StreamingStep` wraps a trained `st*` model for chunk-at-a-time inference with explicit state tensors (frontend conv history, per-layer K/V cache, depthwise conv history) so the ONNX has fixed shapes. `export.py` writes `*_stream.onnx` automatically when `causal and pos=="rope" and chunk is not None`. Any change to the causal/RoPE/chunk-mask paths in `model.py` must be mirrored in `StreamingStep` — verify with `check_streaming.py` (expect ~1e-6 max diff, 100% argmax agreement). At inference, noise normalisation uses a past-6 s buffer (`stream_decode.py`), unlike training's whole-clip estimate. After a few seconds of noise only, a causal student stops decoding even strong signals (a model property: full-sequence inference fails too; `check_streaming.py` and per-clip evals cannot see it), so `StreamingDecoder` resets its state after `reset_after_s` (4 s) with no character and replays the last 2 chunks. qsosim's decoders patch only `_emit`, so they get the reset too. This happens only when the stacked context outlives the 12 s training clips (10 past chunks); models with 2 past chunks (7.4 s) do not need it, and the app's engines (`deepcw_gui/engine.py`, `core/src/engine.rs`) and the CoreS3 skip the reset for them (`stream_decode.needs_idle_reset`, `Meta::needs_idle_reset`, `Config::idle_reset_s`).
- **W1AW eval set** (`w1aw.py`): `fetch` scrapes ARRL archive pages (some pages use absolute URLs); `build` uses the teacher's timed greedy output, aligned to the transcript with difflib, to cut runs at word gaps into ≤11.5 s clean segments (int16 `.npz` in `data/`, gitignored because the audio is ARRL's). `load_eval()` returns the same `{snr: (audio, texts)}` shape as `fixed_eval_set`; SNR ≥ 90 means no noise added. It is wired into `train.py --eval-w1aw`, `evaluate.py --w1aw` and `stream_decode.py --w1aw`.
- Local attention via `--attn-left/--attn-right` is a training-time mask only; cached inference exists only for chunk attention (`st*`).
- **Look-ahead** (`lookahead_chunks`, preset `st96la`): only the top encoder layer may attend to the next chunk, so latency grows by exactly one chunk. `StreamingStep` keeps the top layer's input for the pending chunk as state and returns the *previous* chunk's log-probs (drop the first output; metadata `lookahead_chunks`).
- **Prosign tokens** (`--prosign-tokens`, `num_classes=46`): BK/KN/AR/SK get class ids 42–45 after BLANK. KL folds them onto the first letter (`prosign.fold_kd`). Export and `StreamingStep` fold them back to the 42-class contract with `prosign.Fold42`, which carries one frame of state.
- **DistillCW, the skimmer app** (`apps/distillcw/`, named apart from DeepCW itself; its own Cargo workspace: `core`, `cli` = `distillcw-cli`, `gui/src-tauri` = Tauri 2 + Svelte 5): a Rust port of `deepcw_gui/engine.py` + `audio.py` (the torch-free Python reference, no screen), `scripts/stream_decode.StreamingDecoder` and `qsosim.Steer`, using ort (onnxruntime linked statically). `cargo test -p distillcw-core` checks it against `core/tests/data` from `scripts/make_distillcw_golden.py` (run with `.venv-gui`); regenerate after changing any of those Python files. The GUI embeds `apps/distillcw/models/model_stream.onnx(.json)` (H0 = st120la with 2 past chunks and long clips, `runs/h0_long`, 2026-12-17; st96la_c is kept beside it as `st96la_c_stream.onnx`; un-ignored in `.gitignore`; `distillcw-cli` prefers a `models/` folder beside its executable, so refresh `target/release/models/` after a swap) with `include_bytes!`. `core/src/demo.rs` ports qsosim's World/Operator (simpler fading) for the demo; keep its protocol in step with `qsosim.py`. Release builds without `tauri build` need `--features tauri/custom-protocol`, else the window looks for the Vite dev server.
- **ESP32 decoder** (`embedded/`, design in `docs/en/esp32.md`; M5Stack CoreS3, one station, model st120la): `embedded/tiny` = `distillcw-tiny`, a `no_std` + `alloc` port of `StreamingStep` and of `distillcw-core`'s `StreamingDecoder`, reading a `.dcwt` blob from `scripts/export_tiny.py` (BN folded). Any change to `streaming.py`, `prosign.Fold42` or the core decoder must be mirrored there; `cd embedded && cargo test` compares it with ONNX Runtime (same text, log-probs within 1e-3) for every model pair present in `export/`. `tiny/src/front.rs` is the single-mode lock + channel filter, `tiny/src/resample.rs` the resampler (both checked against `distillcw-core`). `embedded/icom` = `distillcw-icom`, the IC-705 network-remote client (sans-IO `Client` + `net::Radio` over UDP; `cargo test -p distillcw-icom` against a simulated radio). `embedded/cores3` is the app (needs the ESP toolchain; not a workspace member). Rules learned on the board: `par2` jobs write only buffers allocated in the same call; the SIMD dot products are our own (`cores3/src/main.rs`; esp-dsp's int8 one gave wrong products with both cores busy); spawn threads with `Builder::stack_size` (std ignores the spawn configuration's size); never sleep under 10 ms (a busy wait on esp-idf); nothing on core 1 may preempt the `par2` worker mid-job (core 0 waits): other core-1 tasks sit below it and run while it sleeps; the int8 products keep the branch loop (esp-dsp's fused-load loop gave run-to-run differences on two cores). `cores3/src/diag.rs` logs per-task CPU, decoder parts and `par2` waits every 20 s; `DCW_EXP=bench|check|demo` at build time. The S3 models (st120la with 2 past chunks, and st96x4, the one flashed) are kept with their training state in `models/s3/` (un-ignored; `models/s3/finetune.sh` continues them). Flash with esp-idf's bootloader (`--bootloader …/out/build/bootloader/bootloader.bin --flash-mode dio --flash-freq 80mhz --partition-table partitions.csv`); a fresh clone needs `cores3/sdkconfig.gen.defaults` written once by hand (esp32.md stage 4). Without a checkpoint, `scripts/onnx_to_tiny.py` makes the `.dcwt` from the app's streaming ONNX. Wi-Fi and radio credentials live only in NVS. The whole ESP32 app is MIT and written here; mfsk-core's IC-705 and board code (GPL, the user's own) is a reference only, never copied.
- **Pileup / skimmer channel** (`pileup.py`, `channel.py`): scenes with labelled wanted station; `channel_view` = shift to 800 Hz + FIR. `pileup.score(..., clips)` counts only the wanted station (co-channel tail-enders are ignored). Checkpoints are chosen by strong-signal CER (`--select strong`); W1AW evals skip runs under 12 wpm.
