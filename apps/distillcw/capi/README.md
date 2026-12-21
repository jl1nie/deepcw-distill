# DistillCW C API

A CW (Morse) receiver for your own program: audio in, decoded characters out, for every
station in the passband (Skimmer mode) or one (Single mode). The model (H0b) is built into the
library. MIT license.

The guide, with what matters in a real-time program (delay and the peek, transmitting, CPU,
trusting a copy, run and S&P): https://github.com/jl1nie/deepcw-distill/blob/main/docs/en/integration.md
(Japanese: docs/ja/integration.md). The functions are documented in `distillcw.h`.

## Files

| | Windows (x64) | macOS (Apple Silicon) |
|---|---|---|
| shared library | `distillcw.dll`, import library `distillcw.dll.lib` | `libdistillcw.dylib` (install name `@rpath/libdistillcw.dylib`) |
| static library | `distillcw.lib` | `libdistillcw.a` |
| system libraries the static one needs | `native-libs.txt` | `native-libs.txt` |
| header, example | `distillcw.h`, `decode_wav.c` | the same |
| for CPUs with AVX2 and FMA (x86-64-v3) | `x86-64-v3/`: the same three, 10% faster; they do not start on older CPUs, so load them only when `IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE)` | (arm64) |

## Build the example

macOS:

```bash
cc -O2 decode_wav.c -L. -ldistillcw -Wl,-rpath,@executable_path -o decode_wav
./decode_wav recording.wav        # 16-bit PCM WAV
```

Windows (Developer Command Prompt):

```bat
cl /O2 decode_wav.c distillcw.dll.lib
decode_wav recording.wav
```

From source: `cd apps/distillcw && cargo build --release -p distillcw-capi`
(`target/release`).

## In short

```c
dcw_model *m = dcw_model_builtin(1);     /* int8 */
dcw_rx *rx = dcw_rx_new(m, 48000);       /* your audio's rate */
dcw_model_free(m);
dcw_rx_set_filter(rx, 700, 500);         /* the radio's CW filter: pitch, width */
/* worker thread, every block, without gaps: */
dcw_rx_push(rx, samples, n);
dcw_char ev[64];
size_t k = dcw_rx_poll(rx, ev, 64);      /* .channel .freq .t .prob .text (" " = word gap) */
```

Other languages call the same functions through their C interface (C#: P/Invoke, Python:
ctypes, Delphi: external).
