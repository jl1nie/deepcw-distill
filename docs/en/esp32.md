# CW decoder on the M5Stack CoreS3: design

[日本語](../ja/esp32.md) · Installing and using it: [cores3.md](cores3.md)

Status (2026-12-22): stages 0–3 done; stage 4 works over Wi-Fi (the USB path is not
started); on-air trials (stage 5) are next. The released firmware is 0.2.0 (2026-12-19): it
follows both sides of a QSO within 100 Hz of the pitch and takes the first caller after our CQ
without a tap ([results.md](results.md), "CoreS3: both sides of a QSO"). The desktop programs
now run the same engine, distillcw-tiny, in int8 (DistillCW 0.4.1); the comparisons with ONNX
Runtime below are from before that. The firmware runs **S1b** (`st96x4`: 4 layers of
width 96, 2 past chunks, 0.63 M parameters; `models/s3/s1b`, how it was made in
[training.md](training.md), section 4.2) with the lock the operator decides (section 7, "the
operator decides"). A preview build is released: [cores3.md](cores3.md) to install and use
it. The text below keeps the design as it was planned; where the model differs from it,
section 7 says what changed and why (st120la first, then `st96x4` for speed).

A stand-alone CW decoder on an M5Stack CoreS3 that copies the one station tuned on an
IC-705 and shows the text on the CoreS3's screen. Two uses:

1. **Demo**: decodes audio clips built into the firmware, so anyone can see what it does
   without a radio (the speaker is off in the release build: `SPEAKER` in `cores3/src/main.rs`).
2. **On the air**: takes the IC-705's receive audio over Wi-Fi (the radio's network remote)
   or over USB, and decodes the station in the passband.

Everything here (engine, IC-705 client, app) is written for this repository under the MIT
license. The IC-705 network code and board code in the author's mfsk-core project are used
only as a reference to confirm the protocol and the board's behaviour.

## 1. Scope

- **The use: SOTA/POTA activation.** Portable, one IC-705. Two situations:
  - **Tuning:** the operator tunes a station into the window marked on the waterfall (the
    CW pitch ± 100 Hz), by eye.
  - **Calling CQ:** our frequency stays put. The only pileups are small ones after our CQ
    (a few callers, mostly on 40 m).
  
  Dense skimmer pileups are not this device's job: they belong to a fixed station with CPU
  to spare (the desktop app). The S3 model may be trained for these scenes alone
  (`train.py --scene-mix s3`).
- **One station.** The CoreS3 locks onto a keyed signal in the tuning window and follows
  it. No skimmer: every channel needs its own model state, and the state is the scarce
  resource here.
- **Receive only.** No keying, no PTT. CI-V is read only, to show the frequency and mode.
- **Model: st120la** as planned (4 layers of width 120, one chunk of look-ahead). Its
  streaming state is 17% smaller than st96la_c's, and it is at least as accurate (see
  [results.md](results.md)). Now `st96x4` (S1b): as accurate as st120la with 2 past chunks
  and about 20% faster per step on the board (section 7, "a narrower model").

## 2. Hardware and budget

| | M5Stack CoreS3 |
|---|---|
| SoC | ESP32-S3, two Xtensa LX7 cores at 240 MHz, single-precision FPU, PIE SIMD (no NPU) |
| Memory | 512 KB internal SRAM, 8 MB PSRAM, 16 MB flash |
| I/O | 320×240 touch screen, speaker, Wi-Fi, USB-C (host or device) |

| What the decoder needs | Amount | Where |
|---|---|---|
| Weights, st120la, float32 | 0.96 M × 4 B = 3.8 MB (int8: 1.0 MB) | flash, read in place |
| Streaming state | 164,839 floats = 660 KB (K/V in fp16: about 360 KB) | PSRAM |
| Noise history (6 s × 65 bins) | 26,000 floats = 104 KB | PSRAM |
| Scratch for one chunk | about 100 KB | internal SRAM |
| Compute | about 38 M multiply-adds per second of audio | one core |

At an assumed 0.3–0.5 multiply-adds per cycle in float32, one 0.48 s chunk takes 0.15–0.25 s
on one core: real time with room to spare. If it does not, the weights go to int8 with PIE
kernels (several times faster), which stage 2 is for. Weights are read once per chunk:
every matrix multiplies all 16 frames of the chunk in one pass, so a weight row is fetched
from flash once and used 16 times.

The 32 KB data cache is shared by both cores (measured in mfsk-core: two working sets in
PSRAM that exceed it slow each other down many times). The model runs on one core; audio,
network and screen on the other.

## 3. Architecture

```
 source                    front end (3200 Hz)                         engine
┌───────────────┐   ┌──────────┐   ┌─────────────┐   ┌──────────┐   ┌──────────────┐   ┌──────────┐
│ baked clip    │──▶│ resample │──▶│ lock + AFC  │──▶│ channel  │──▶│ spectrogram, │──▶│ st120la  │
│ IC-705 Wi-Fi  │   │ to 3200  │   │ (strongest  │   │ to 800 Hz│   │ noise (6 s)  │   │ 1 chunk  │
│ IC-705 USB    │   └──────────┘   │  signal)    │   │ 50 Hz FIR│   └──────────────┘   │ = 0.48 s │
└───────────────┘                  └─────────────┘   └──────────┘                      └────┬─────┘
                                                                                           ▼
                         screen ◀── text + confidence ◀── greedy CTC, prosign fold, reset after 4 s
```

The front end and the decoding logic are those of DistillCW's Rust core (`distillcw-core`):
the same resampler, channel filter, spectrogram, noise estimate, greedy CTC, confidence and
reset, so the CoreS3 copies what the desktop app copies. Single mode on the desktop is the
model for the lock: lock onto the strongest keyed signal, follow it, let go after 5 s
without it; a tap moves to the next station heard and holds it. Since 2026-12-18 the CoreS3 lets the
operator decide instead (`Config::manual`, stage 4 below).

### Crates (all MIT)

| Crate | Path | Target | What it holds |
|---|---|---|---|
| `distillcw-tiny` | `embedded/tiny` | `no_std` + `alloc`, host and ESP32 | The model (weights loaded from a blob, chunk inference with state), spectrogram and noise, greedy CTC with prosign fold and reset; later the resampler, channel filter and lock |
| `distillcw-icom` | `embedded/icom` | `std` (host and esp-idf) | IC-705 network remote client: login, audio stream, pings, CI-V read |
| `distillcw-cores3` | `embedded/cores3` | `xtensa-esp32s3-espidf` | The app: sources (baked, Wi-Fi, USB audio), tasks, screen, touch, speaker, settings |

`distillcw-tiny` and `distillcw-icom` build and test on the host. The app crate needs the
ESP toolchain and is kept out of the host workspace.

### The model blob

`scripts/export_tiny.py` writes a checkpoint as one file (`.dcwt`): a header with the
configuration (width, layers, heads, chunk, past chunks, kernel, front-end channels,
classes, look-ahead), then named float32 tensors, each 4-byte aligned. Batch norms are
folded into the convolution before them at export, so the engine has no batch norm. The
firmware embeds the blob and reads the tensors in place. A 14th configuration word,
`mixer_kernel`, is 0 for attention and otherwise the kernel of the attention-free token
mixer (preset `st120c`); blobs with 13 words are attention models.

Without the checkpoint (a fresh clone has no `runs/` and needs no torch),
`scripts/onnx_to_tiny.py` writes the same blob from a streaming ONNX and its `.json`
(onnx and numpy only): the exporter has already folded the batch norms, and each anonymous
MatMul weight is named after the bias added right after it. From the app's model,
`python scripts/onnx_to_tiny.py apps/distillcw/models/model_stream.onnx --out
export/st120la.dcwt`; `vs_onnx` then checks it against the ONNX.

### The engine (per 0.48 s chunk)

1. Front end: three causal 3×3 convolutions (time stride 2, then 1; frequency stride 2),
   each fed the last 2 input frames of the previous chunk, ReLU; 48 × 9 → 120 linear,
   LayerNorm.
2. Three lower Conformer layers: half FFN, attention over the cached 160 frames and the
   chunk (RoPE, 4 heads of 30), causal depthwise convolution (kernel 15, cache of 14),
   half FFN, LayerNorm.
3. The top layer with look-ahead: finishes the *previous* chunk, which may attend to the
   new one; its input is kept as state (`pend`).
4. Output LayerNorm, classifier (46 classes), log-softmax, prosign fold to 42 classes
   (carries one frame of state).

This mirrors `deepcw_distill/streaming.py` operation for operation, so the reference for
every number is the exported ONNX.

## 4. Audio sources

| Source | Format | Notes |
|---|---|---|
| Baked clips | 3200 Hz, 16-bit, in flash (384 KB a minute) | Synthetic only (this repository's generators); W1AW recordings belong to ARRL and are not embedded |
| IC-705 over Wi-Fi | 8 kHz, 16-bit mono, 20 ms UDP packets | The radio's network remote (control port 50001; audio and CI-V ports from its status). Our own pings every 500 ms are required, or the radio stops the audio after about 90 s. Lost packets are filled with silence. One client at a time: not with wfview or RS-BA1 |
| IC-705 over USB | USB Audio Class, 48 kHz 16-bit | The CoreS3 is the USB host; it decides host or device at boot from VBUS |

The radio's account and the Wi-Fi network are set from the CoreS3 (a settings page served
over Wi-Fi, stored in NVS), never compiled in.

## 5. Screen

- Top: a waterfall of the passband with the locked frequency.
- Middle: the decoded text, large; characters below 60% confidence in amber (they were faint
  grey, which could not be read: a doubtful character is the one to check by ear).
- Below the text, after a `+`: the other callers of the last stretch of receive, read while we
  transmit. Only whole calls are listed (`SideReader::calls`): the shape of a callsign, no
  amber character, and not cut by the ends of the audio kept (at the end judged from the
  channel's own audio: keying in its last 0.4 s; the detector, looking back 1.5 s, marked
  60% of reads as cut). Up to 3 stations seen at least twice are read, skipping only the one
  decoded (skipping every frequency locked onto, the early start at the pitch included, had
  left out the callers near the pitch). On the CQ corpus 58 of 66 calls shown are right
  (88%) and 55 callers are found, against 19 of 21 and 18 before. Of the callers still
  missed, most call within 20 Hz of the station we answer (inside its channel) or are
  misread; reading 5 stations finds no more than 3.
- Bottom: source, frequency and mode (CI-V), SNR, time per chunk, free memory.
- Touch: a tap anywhere moves to the next station heard in the last 4 s, up in frequency
  (round to the lowest after the highest), and holds it. A strip right of the waterfall marks
  those stations (yellow; the locked one red). The waterfall shows the band the stations
  are looked for in: 300 Hz below the CW pitch to 500 Hz above (400-1200 Hz at 700 Hz). A
  dotted cyan line marks the pitch, sparser dots and a shaded strip mark the tuning window
  (pitch ± 100 Hz).
  With only one station heard, a tap changes nothing.

## 6. Stages

| Stage | Work | Done when |
|---|---|---|
| 0 | `distillcw-tiny` on the host: blob export, inference, spectrogram, CTC, reset | Log-probs match ONNX Runtime closely and the text matches exactly on synthetic clips |
| 1 | CoreS3 bring-up: decode a baked clip, text on the screen | Same text as the host; a 0.48 s chunk in at most 0.25 s |
| 2 | Only if needed: int8 weights, fp16 K/V, PIE kernels | As stage 1 (done within stage 1: int8 weights and K/V, esp-dsp SIMD) |
| 3 | The demo: waterfall, text, speaker, touch (and the stage 1 text on the screen) | |
| 4 | IC-705 over Wi-Fi and USB, lock and AFC, CI-V display | 30 minutes of reception without a break |
| 5 | On the air | |

## 7. Verification

- Stage 0: for the same audio, `distillcw-tiny` and `distillcw-core` (ONNX Runtime) give
  the same text, and log-probs within 1e-3. Tests run with `cargo test` on the host
  (`cd embedded && cargo test`; the model pairs are made by `deepcw_distill.export` and
  `scripts/export_tiny.py` into `export/`).

  Measured (2026-12-13): on four clips (strong, −8 dB, a 9 s noise gap that triggers
  resets, a pileup through the channel filter) both st96la_c and st120la give the same text
  and the same resets; the largest log-prob difference is 3.4e-5. On the host's CPU the
  plain-Rust engine needs 13 ms per second of audio against ONNX Runtime's 3 ms; it also
  builds for a bare-metal target (`riscv32imafc-unknown-none-elf`).
- Stage 1 on: the firmware logs its text and per-chunk time over serial for the baked
  clips; the host test knows the expected text.

  Measured (2026-12-13, st120la final, `embedded/cores3`): the three clips give the host's
  text. A chunk takes a median 244 ms (90%: 245 ms; a rare 290 ms); a reset replays two
  chunks, about 685 ms, which a 1 s audio buffer absorbs. 0.52 s of work per second of
  audio. What got it there, from 4.4 s per second of plain float32 Rust:
  - int8 linear layers (weights per row, inputs per frame) with esp-dsp's SIMD dot product
    (91 cycles for 128 values; float32 runs about 4 cycles a value on this core);
  - int8 attention with int8 K/V caches: keys are cached already rotated by their absolute
    position (scores depend only on relative position), so nothing is re-rotated per chunk;
    the caches drop from 643 KB to 219 KB of state;
  - both cores: linear layers split by output rows, attention by heads, through a
    polled hand-over (0.3 µs; a FreeRTOS channel cost 92 µs a call, ~185 calls a chunk);
  - single-precision exp (libm's works in double, done in software here), an FFT for the
    spectrogram, a radix select for the noise quantile;
  - memory placement: weights (985 KB int8) and state in PSRAM, scratch buffers up to
    64 KB in internal SRAM (a higher limit pushed other buffers out and was slower).

  `tiny/tests/int8.rs` (`DISTILLCW_TINY_SWEEP=1`) checks int8 against float32 over 196
  synthetic clips: no added errors from +30 to 0 dB, the same error rates at −10 and
  −12 dB.
- Stage 3: the demo decodes in its own task (priority 2) below the screen task (5), so the
  waterfall keeps moving while a chunk is computed. Five clips (40m +3 dB with QSB and QRM,
  15m DX at −10 dB, +1, −10, −5 dB with a gap), three cycles: the host's text every time.
  With the screen task preempting it, a chunk takes about 420 ms (a lock that replays the
  buffer, up to 1.1 s). `CHECK_DETERMINISM` in `cores3/src/main.rs` runs the model over
  fixed input six times on two cores and on one and logs whether every run gave the same
  numbers. Two pitfalls found on the way:
  - esp-dsp's int8 SIMD product (`dsps_dp_s8_aes3`) gave wrong products now and then once
    another task shared core 0 with the decoder and both cores worked: 4 to 6 runs of 6
    differed, and the text with them. The same instructions in our own code give the same
    numbers every time; the cause in esp-dsp's copy is not known. The firmware now uses its
    own SIMD products (int8 and float32, inline assembly in IRAM).
  - `std::thread::spawn` ignores the stack size in esp-idf-hal's spawn configuration: the
    core-1 worker had about 4 KB. Spawn with `std::thread::Builder::stack_size`.
- Stage 4 (2026-12-14): `embedded/icom` (`distillcw-icom`) is the network-remote client, a
  protocol state machine with no sockets plus a UDP driver; `cargo test -p distillcw-icom`
  runs it against a simulated radio (login, two minutes of audio with the radio wanting our
  pings, CI-V reads, wrong password, refused stream, a radio holding an old session or its
  CI-V, lost packets filled with silence, and once over UDP). `examples/listen.rs` takes the
  real radio's audio on the host (and can set frequency and mode for a test; the CoreS3 only
  reads). The CoreS3 boots to a menu (IC-705, demo, setup); settings live in NVS, entered on
  a page the CoreS3 serves as an access point. `tiny/src/resample.rs` ports the desktop
  resampler (8 and 48 kHz to 3200 Hz, bit-identical). Found on the board: a sleep shorter
  than one FreeRTOS tick (10 ms) is a busy wait on esp-idf, and the network task above the
  decoder starved it and the screen; after a reset mid-session the IC-705 kept CI-V for the
  old session (the client starts again after 15 s of audio without CI-V; the radio takes
  about 90 s to let an old session go). On the air the lock wandered between stations as
  they took turns: a station is now let go after 15 s without it (a held one never), and
  stations stay candidates for 15 s. The footer shows how far the decoder is behind, and
  that showed the problem: on the air the decoder did not keep up. It fell behind by about
  0.2 s every second (80 s after 6 minutes), so the text came late and stale.

  Fixed (2026-12-14), measured with the fake IC-705 of `docs/ja/wifi_eval.md`: the delay
  now settles at 0.2–1.8 s (3.6 s at most in 6 minutes, after a run of resets), with no
  packet lost. `cores3/src/diag.rs` logs, every 20 s of audio, each task's share of each
  core (FreeRTOS run-time stats), the decoder's parts (`tiny::prof`), the model steps per
  chunk and the time core 0 waits on core 1. What it showed: core 0 had no idle time (the
  decoder 77 %, the screen 11 %, the network task 8 %, Wi-Fi 5 %), and the decoder needed
  about 1.0 s of CPU per second of audio, against a model step of about 330 ms alone (not
  stage 1's 244 ms: the demo clips and partial attention contexts flattered that figure).
  The changes, all with the same numbers as before:
  - The network task moved to core 1, below the core-1 worker (9 against 10). The worker
    used to spin between jobs and would have starved it; it now sleeps on a FreeRTOS task
    notification after about 50 µs without work, and `par2` gives the notification (a job
    it has not taken in time, core 0 runs itself). Above the worker (11) the network task
    stopped jobs halfway and core 0 waited 59 ms per second of audio; below, 8 ms.
  - `tiny::ops::dot_i8_rows`: one int8 vector against many rows in one call (a weight row
    against the chunk's 16 frames; a query against every cached key; the attention weights
    against every value row), in place of one call per dot product, about 60 of whose
    79 cycles (32 bytes) were the call. A 16×120→240 linear layer went from 1.49 to about
    1.1 ms. `tests/rows.rs` checks it gives bit for bit the per-row results. The firmware's
    kernel keeps `pie_dot_i8`'s branch loop: esp-dsp's loop (zero-overhead, the multiply-add
    fused with a load) is 2–4 % faster, but in one check of six runs on two cores it gave
    different numbers every run, as esp-dsp's own product did, and the branch loop never.
  - int8 quantization without branches, four values at a time (an in-order core overlaps
    their latencies): 48 cycles a value to 28 (`ops::quant_tests` checks the same output).
  - The channel filter and the lock's spectrum split between the two cores; the waterfall
    computes only the frames it shows (`Frames::push_every`).
  - The conv modules' GLU and depthwise conv split their channels between the two cores,
    and the depthwise conv sums a channel's 16 frames tap by tap (its kernel is no multiple
    of 4, so the SIMD product never applied): 40 to 26 ms per second of audio (2026-12-16).

  Two traps on the way. A fresh clone's first build fails to find `partitions.csv`
  (esp-idf-sys builds before `build.rs` writes `sdkconfig.gen.defaults`): write that file
  once by hand (`CONFIG_PARTITION_TABLE_CUSTOM_FILENAME="<absolute path>/partitions.csv"`).
  And plain `espflash flash` writes its own bootloader with DIO at 40 MHz; flash with
  esp-idf's bootloader (`--bootloader target/.../esp-idf-sys-*/out/build/bootloader/bootloader.bin
  --flash-mode dio --flash-freq 80mhz --partition-table partitions.csv`), which switches to
  QIO itself (`--flash-mode qio` boot-loops: the ROM cannot load the bootloader so). The
  flash mode did not change the speed. `DCW_EXP=bench` (build-time) logs micro-benchmarks
  at boot, `DCW_EXP=check` runs the determinism check, `DCW_EXP=demo` boots to the demo.
- Stage 4, the S3's own scenarios (2026-12-15). The rules for choosing a station were
  tuned on the host (`decode_stream`, the device's int8 path; `scripts/eval_wifi_model.sh`).
  The device itself is used for what only it shows: lag, CPU, memory, task contention.
  About a minute of the most demanding corpus shows the trend there.
  - **Choosing the station.** A station 10 dB stronger than the one at the pitch was taken
    from anywhere in the band. Now that happens only for 3 s after our own transmission,
    and only within 100 Hz of the pitch (`strong_cq`). Otherwise the station at the pitch
    stays, because the operator tuned it in. With nothing in the window, nothing is taken
    (`window_only`), but the operator's "next station" may go outside the window. With the
    150k model (host, int8): crowded band 51.2% → 45.4% CER, CQ unchanged at 18.8%, dial
    10.2% → 11.1% (two scenes of 20).

    After our CQ the loudest caller in the window is now taken (`strong_db` 0 instead of
    10 dB; 2026-12-15). Traced on the CQ corpus, most calls lost after our transmission were
    lost by the lock, not the model: the wanted caller (the loudest, whom the operator
    answers) was dropped for a weaker one nearer the pitch. Calls copied: 142 → 162 of 246,
    CQ CER 18.2% → 14.3% (S3 model); the other corpora have no transmissions of ours and do
    not change. Making the loudest the rule everywhere (`--strongest`) gave the same in CQ
    but cost the crowded band 45 → 50%. While choosing again after our transmission, the
    lock now moves only to a station 1 dB stronger than the locked one is (`switch_db`;
    every move costs a catch-up): 163 calls, 369 locks instead of 379; 2 dB and more lost
    calls. What is still lost is mostly a short call whose caller fades under one who keeps
    sending, and callers of about the same strength within 20 Hz of each other.

    The lag after going back on receive (up to 4.3 s once, in the second over after boot)
    is the catch-up of the new lock: the audio since receive began, about 0.7 s of work per
    second of it. On the host, waiting 0.5–2 s before choosing (`decide_after_s`) saved
    under 2% of the model steps, so it stays off.
  - **The decoder rests while we transmit.** It runs 1.5 s after the transmission starts,
    long enough to finish the last characters it heard, then stops until we are back on
    receive (`tx_tail_s`). On the CQ corpus the model ran 44% fewer steps, with the same
    text. Before this change, the device fell up to 9 s behind in CQ operation, with core 0
    never idle.
  - **A cap on the lag.** The app tells the decoder how far it is behind
    (`Single::set_behind`). Over 1.5 s it hurries: a lock replays only the last 1.5 s, not
    3 s, and an idle reset replays nothing. Over 4 s it sheds: the decoder is not fed (that
    text is lost) until it has caught up. Latency matters more on the air than every
    character.
    
    On the device, the first 100 s of the CQ corpus showed lag of 6–8 s before both changes
    and 0.1–1.6 s after; core 0 is now 29–72% idle.
    
    This does not make room by itself. Steady reception still needs about 1.0 s of work per
    second of audio: the model about 0.8 s, at 370–400 ms a chunk against 244 ms alone in
    stage 1, and the front end about 0.2 s. Finding where the extra 50% goes is next.

    Where it went (2026-12-15, finer `prof` parts; ms per second of audio, the sweep): the
    model 846 = front end 171 + encoder layers 668 + output 8; spectrogram and noise
    estimate 110, channel filter and lock 75, the screen 65 on core 0.
    - The screen task moved to core 1 in radio mode (priority 8, below the network task and
      the worker; 16 KB of stack, of which about 10 KB is used: 32 KB did not fit in
      internal RAM once Wi-Fi was up). Core 1 had been half idle. A model step went from
      371 to 347 ms (nothing else now competes on core 0), core 0 has 2–9% idle, and the
      lag in the first 80 s of the sweep stays at 0.1–2.6 s.
    - Not adopted: batching the front-end convolutions (all time steps in one `QLin` call).
      Bit-identical, but slower on the device (front end 171 → 226 ms/s with 64 KB buffers,
      ~219 with 32 KB): the larger buffers cost more than the calls saved.
    - Not reduced: the model runs 1.06 steps per chunk on the sweep, almost all from the
      idle resets' 2 replayed chunks. Dropping the replay (0 or 1 chunk) raised the sweep's
      CER from 6.0% to 8.1–8.7%, and resetting after 6 s instead of 4 to 7.2%, so the 5%
      stays. In CQ operation there is almost no replay to save.
  - **The CW pitch** is the operator's choice (the IC-705's setting, 300–900 Hz, read over
    CI-V). The band searched and the waterfall move with it (`Single::set_pitch`). Merely
    widening the band (150–1200 Hz at a 400 Hz pitch) failed: the detector's floor, the
    median over the band, fell below the noise inside the rig's filter, so noise peaks
    passed. The AFC then drifted off the station between its overs: 32.6% CER on the
    sweep at 400 Hz, against 6.0% at 700. With the band moving with the pitch it is 5.8%.
    The model needs no change for this: the channel always moves the station to 800 Hz.
- Stage 4, following the dial (2026-12-14). On the air the operator brings the station they
  want into the decoder's narrow channel with the IC-705's dial, so the CoreS3 reads the
  frequency every 0.2 s over CI-V (it was 1 s) and hands each change to the decoder
  (`Single::dial`; in CW and USB the dial up moves the stations down in the audio, in CW-R
  and LSB up). Under the channel's width (50 Hz) in all since the lock, the lock follows the
  station and the decoder runs on; past it, the lock is let go, and once the dial has been
  still for 0.3 s the decoder starts afresh at the pitch (noise estimate kept, as after our
  own transmission) and the first detection puts the channel on the station there. Tested
  with tuning scenes (`make_wifi_eval.py --tune`: the operator goes from station to station;
  `fake_radio --dial` reports the dial over CI-V). On the host, 60 minutes: character error
  rate 44.5% without the dial, 36.3% with it. On the CoreS3, 20 minutes: 30.5% (the host's
  same path 28.1%), no packet lost. What is left is mostly the first transmission after a
  move (33% against 31–45% later): the model reads badly from the middle of a transmission,
  the same weakness that loses the start of a reply that comes the instant we stand by.
  Training with clips that start mid-transmission (`--mid-start`) is the fix being tried.
  With the dial moving, the decoder runs 1.1 model steps per chunk (restarts and replays),
  and the delay grew to 5–12 s over 20 minutes: too little margin yet. Without dial moves the
  delay stays at 0.2–1.6 s.
- Stage 4, back on receive after our CQ (2026-12-16). The delay on the CoreS3 rose to
  0.9–1.9 s for 3–5 s after 20 of our 25 transmissions in the CQ corpus's first 5 minutes,
  about 2 s into receive, just as the caller sends the call. The lock came at the first
  detection after receive, and the 2 s of audio since then, plus one chunk of silence (the
  lead), were decoded in one burst: about 1.5 s of computing with a few percent of the CPU
  free. Now (`Config::rx_at_pitch`) the decoder starts at the pitch the moment receive is
  back, with the lead; the first station found within 20 Hz just moves the channel onto it,
  one farther is locked onto with its catch-up but no second lead. On the CoreS3 over the
  same 5 minutes: 7 delays over 0.8 s instead of 20, 1.5 s at most, 15 s in all instead of
  60. On the host, the CQ corpus's CER went from 14.4% to 15.2% (+0.8, 95% interval
  0.0–1.7: short low-SNR calls); the QSO corpus is unchanged (18.1%). Tried and dropped:
  without the lead 3 transmissions of 315 were missed instead of 1; a second lead at the
  relock gave 14.8% but twice the delay; keeping the noise estimate frozen until the station
  is chosen, or moving the channel only within 5 or 10 Hz, did not help. Two mistakes made on
  the way: a relock out of the early start had thrown the noise estimate away (the first
  seconds of receive are mostly the caller's keying, so its 90% point is the signal), and
  `--no-lead` had changed `fresh()` to `restart()` as well. The 4 s idle reset is now kept
  only for a model whose stacked context is over 12 s (`Config::idle_reset_s`): st120la with
  2 left chunks (7.4 s) needs none. `scripts/decode_parallel.py` decodes a corpus one scene
  per process (2 minutes instead of 20; within 0.1 point of a whole-stream run then; not for
  comparing locks, results.md 2026-12-18).
- Stage 4, a narrower model (2026-12-16). st96x4 (width 96, 4 layers, 2 past chunks, 0.63 M
  parameters against st120la's 0.96 M) trained from scratch for 150k steps reads as well as
  st120la with 2 past chunks on the regenerated corpora: CQ 15.0% CER against 15.2%, QSO 18.2%
  against 18.1% (both within the 95% intervals). On the CoreS3 a model step takes 251 ms
  instead of 316, core 0 is 29–44% idle instead of 16–35%, and over the CQ corpus's first 5
  minutes the decoder was over 0.8 s behind for 19 s in all (2.9 s at most) instead of 29–31 s
  (3.0–3.9 s). It is the model flashed now; both are kept in `models/s3/` with their training
  state and recipes (`models/s3/finetune.sh` goes on with both on the current training
  scenes). What is left of the delay comes after our transmissions where the lock moves twice
  or more within one stretch of receive (26 of 452 stretches): each move replays the audio
  since the return to receive, up to 3 s. In 8 of them the lock left the wanted station on a
  fade (another caller 1–2 dB louder for a moment, `switch_db`); that margin is control logic,
  to be tuned on the host.
- Stage 4, back on receive, tuned (2026-12-16, st96x4, CQ corpus on the host and the CoreS3's
  first 5 minutes). Most of the CER the early start had cost came from the relock leaving out
  the chunk of silence: with it (`Config::lead_relock`) the CQ corpus reads 14.8% instead of
  15.2% (14.4% without the early start). The relocks themselves are cut by choosing the
  station by its power summed over the detections since receive (`strongest`, `accumulate`)
  instead of by one detection: two or more relocks in a stretch 26 → 15, the wanted station
  left on a fade 16 → 9, CQ CER 14.4% → 14.2%. A 3 dB switching margin did as much on its own
  (19 and 10); 6 dB, or a 1.5 s window for switching, lost the station to switch to (16.0% and
  18.2%). On the CoreS3 the decoder was over 0.8 s behind for 12 s in all (1.4 s at most),
  against 25.5 s (2.9 s). The cost: on the QSO corpus 19.2% against 18.3% (+0.9, interval
  −0.3 to +2.6), all of it in scenes with two stations near our partner, where the louder one
  is taken; staying on the partner (`keep_partner`) made both corpora worse. Both settings are
  on in the CoreS3 now. Training st96x4 50k steps more on the scenes where callers send once
  (`models/s3/finetune.sh`) gave nothing (CQ +0.4, QSO +0.4, both within the intervals).
- Stage 4, staying on the QSO partner (2026-12-16, st96x4, host only; not on the CoreS3 yet).
  On the QSO corpus the lock left the partner in the middle of its transmission 25 times in
  386, and was not on it 0.5 s into the transmission 161 times: every return to receive chose
  the station again, as after a CQ, and a fade let a nearby station win. A channel fixed at
  the pitch (`--fixed`, no AFC, no choice) is no answer: CQ callers spread over ±100 Hz (the
  POTA CW guide asks hunters to call 20-100 Hz off), so fixed at 50, 100 and 200 Hz wide the
  CQ corpus reads 43.6%, 32.4% and 17.4% against 14.2%; 200 Hz holds several stations and the
  model then reads any of them (QSO with two nearby stations 43.2% against 33.9%).
  `partner_hold_s` (`--partner --partner-hold 1.5`) keeps the station text was read from before
  our transmission, waits for it that long, and once it is found never leaves it during the
  stretch. QSO corpus 15.6% against 19.2% (−3.6, interval −7.6 to −0.1; with two stations near
  the partner 16.5% against 33.9%), but the CQ corpus 17.0% against 14.2% (+2.8, interval +1.1
  to +4.7): after our CQ the last partner is waited for, and a new caller within 20 Hz of it
  is taken for it. Next: tell CQ from QSO (the length of our transmission, or a key on the
  screen), or let a caller found elsewhere in the first second win over a partner not yet seen.
- Stage 4, the model S1 (2026-12-17). `s3d96` fine-tuned with long clips of several
  transmissions (`models/s3/s1`, `docs/en/model_family_plan.md` step 4) no longer loses the
  start of an over that follows another by a few seconds. On the CoreS3 with `fake_radio` and
  the CQ corpus: in the first 5 minutes, S1 and `s3d96` were each over 0.8 s behind for about
  12 s (1.6 s at most); over 20 minutes S1 was for 83 s (3.0 s at most). The board's text differs
  from the host's (`decode_stream`, same blob and front-end settings) in a few words in either
  model (5 minutes: S1 6 spots, `s3d96` 9; e.g. `VK2TEPWS` / `VK2TEPW`), and its CER is as close
  (20 minutes, 65 transmissions: board 10.3%, host 12.0%); two runs of the same blob differ as
  well, so the difference is the network audio's timing, not the model. S1 is the model flashed
  now.
- Stage 4, the resampler (2026-12-17). The 8 kHz network audio was resampled with linear
  interpolation, which put an image of a strong tone f at 1600 − f Hz (−30 dB for 900 Hz) and
  made every model read garbage on a carrier 190 Hz above the lock; it now uses phase filters
  (`docs/en/model_family_plan.md`, viewpoint 4; fewer products than before). S1 (the carrier
  fine-tune) with it, 20 minutes of the CQ corpus via `fake_radio`: one login, over 0.8 s
  behind for about 85 s (2.9 s at most), as before; 65 transmissions, board 10.9%, host 11.4%.
- Stage 4, the partner by its last word (2026-12-17, host). On the QSO corpus most errors with
  another station within 150 Hz are the lock's, not the model's: transmissions where the lock
  sat over 25 Hz off the wanted station for most of the time (30 of 277 with a log line in
  them) hold 42% of H0's errors, and with the channel at the true frequency the cells read
  19.4% (within 50 Hz) and 12.4% (50-150 Hz) against 31.1% and 21.0%. Waiting for the partner
  (`--partner --partner-hold 1.5`) wins those back but loses the CQ corpus (S1 QSO −3.8, CQ
  +2.9; H0 −1.7, +2.2). `partner_turnover` (`--turnover`) keeps the partner only when the last
  word read from it hands the turn back (K, BK, KN, or a call alone); after TU, 73, 5NN or E E
  its QSO is over and our CQ follows. S1: QSO −1.7 (−3.7 to −0.2), CQ +0.0 (−0.7 to +1.1);
  H0: QSO −2.0 (−4.0 to −0.5), CQ +0.9 (−0.2 to +2.6). Keeping it unless the last word closes
  the QSO (a misread word keeps it) did better on S1's QSO (−3.1) but worse on CQ (+0.9, +0.8
  against `--turnover`), so it was dropped. The CoreS3 now runs with `keep_partner`,
  `partner_hold_s` 1.5 and `partner_turnover`. On the board (S1, 20 minutes of the QSO
  corpus via `fake_radio`, 13 scenes): one login, at most 2.4 s behind; 54 transmissions,
  board 17.5%, host 14.1% with the same settings, host without them 20.7%. The board's excess
  is one scene both read as garbage (+34 of the difference; per scene −0.6 to +9.8 points,
  within noise). S1f the same way: board 15.1%, host 13.2%. The board runs S1 with these
  settings.
- Stage 4, the operator decides (2026-12-18, host; built for the CoreS3, not yet run on it).
  The rules above still changed station within a contact and replayed 3 s on every lock,
  and in portable operation the worst failures are the station changing mid-QSO and the
  decoder falling behind. `Config::manual`: the channel takes the station nearest where the
  operator put it (the pitch, or the station tapped), follows it within `manual_hz` (40 Hz),
  never moves to another by itself and never replays; neither the device's lag nor the text
  read changes what is decoded. `manual_rearm`: back on receive it takes whoever answers
  within reach. Whole QSO corpus, S1: 14.4% against 18.3% with the rules above, left the
  station mid-transmission 9 times against 19; the CQ corpus's callers up to 98 Hz off need
  a tap (38.1% against 14.2% without one). Numbers in results.md (2026-12-18). The CoreS3
  now runs S1b (`models/s3/s1b`) with `manual` and `manual_rearm`. A tap moves to the next
  station heard (up in frequency) and holds it there; a long press (0.8 s) takes the channel
  back to the pitch (`Single::home`), for after a contact with a station tapped far off. On
  the board (20 minutes of the QSO corpus via `fake_radio`, 14 scenes, 58 transmissions):
  11.5%, host with the same settings 14.2%, host with S1 and the rules above 15.7%; at most
  1.0 s behind (2.4 s before), one login.
- Stage 4, first plan: the IC-705 client is tested on the host against a simulated radio, then against
  the IC-705.
