# Building the decoder into a logger

[日本語](../ja/integration.md)

This guide is for developers who put the decoder into a real-time program of their own: a
contest logger, a skimmer feeding a logger, a station controller. First choose the way in
(the table below): an existing logger needs no code at all. [model.md](model.md) gives
the model's contract (the spectrogram, the streaming state, greedy CTC) precisely enough to
reimplement it. This guide gives the rest: where the delay comes from and how to cut it,
what to do while you transmit, CPU and threads, how far to trust a copy, and the operating
rules that turned out to matter in DistillCW's measurements. Each rule has a measurement in
[results.md](results.md); the section is named in brackets.

## Which way in

| You want | Use | What it takes |
|---|---|---|
| Spots of a whole band in the logger you already use (N1MM+, zLog, CTESTWIN and others) | the contest skimmer, `distillcw-skim`: it decodes the band from a SpyServer and serves spots in the DX cluster's format on telnet port 7300 ([app.md, section 11](app.md#11-the-contest-skimmer-command-line)) | no code: point the logger's telnet cluster at it |
| Decoding inside your own program in C, C++, C#, Delphi, Python (ctypes) or anything that calls C | the C API: `libdistillcw` and `distillcw.h` (section 2) | one library to link; the model is built in |
| Decoding inside a Rust program | `distillcw-core` (section 1) | a git or path dependency |
| Only the model, on DSP of your own | the ONNX file and its contract ([model.md](model.md)) | the spectrogram, the streaming state and CTC decoding to write; no channel filter, skimmer or peek unless you write them too |

Sections 3 to 10 apply to every way in but the first.

## 1. The parts

`apps/distillcw/core` (`distillcw-core`, Rust, MIT) holds everything below. Use it as a
git or path dependency (it is not on crates.io); its default backend is distillcw-tiny,
pure Rust, no ONNX Runtime.

| Part | What it does | When you need it |
|---|---|---|
| `decoder::Model` | the weights; `Model::load_as("h0.dcwt", false)` is H0b in int8, as every DistillCW front end runs it (`true`: float32) | always; one per program, shared by every decoder (`Arc`) |
| `decoder::StreamingDecoder` | one station: audio at 3200 Hz in, characters out, each with its output frame and probability (`events`) | a radio already on one station behind a narrow filter |
| `steer::Steer` | the channel filter: mixes a station to 800 Hz, 50 Hz wide, following drift | in front of every decoder (the model was trained with it) |
| `engine::Engine` | the whole receiver: finds the signals, opens a channel and a decoder on each, keeps them tuned, closes the silent ones, handles our own transmission | a passband with more than one station; Single mode |
| `wide::Wide` | a polyphase filter bank cutting IQ (e.g. SpyServer) into sub-bands, an `Engine` each | a whole band from an SDR |
| `resample::Resampler` | any rate to 3200 Hz | almost always |

The model file is `models/s3/h0/h0.dcwt` in this repository (H0b). The ONNX form
(`apps/distillcw/models/model_stream.onnx`) needs the core's optional `ort` feature; a build
without it refuses an `.onnx` model.

```rust
use distillcw_core::{decoder::Model, engine::{Config, Engine}, resample::Resampler};

let model = Model::load_as("h0.dcwt", false)?;          // int8, as the apps
let mut rx = Engine::new(model, Config::default());
let mut rs = Resampler::new(48000.0);                    // the sound card's rate
// in a worker thread, never in the audio callback:
for block in audio_blocks() {                             // f32, any block size, no gaps
    rx.push(&rs.process(&block))?;
    for ch in &rx.channels {                              // open channels: ch.f (Hz), ch.lines
        // ch.lines: text with each character's confidence (percent) and its start time
    }
    for c in rx.closed.drain(..) { /* a channel closed: c.f, c.text, c.t */ }
}
```

`apps/distillcw/cli/src/main.rs` (WAV files and IQ), `apps/distillcw/skim` (the contest
skimmer with its telnet server) and `core/src/ui.rs` (what the window is sent) are complete
programs built on these.

## 2. The C API

`apps/distillcw/capi` (`distillcw-capi`) puts the receiver of section 1 (`Engine`, with the
model built in) behind plain C functions. The header is `apps/distillcw/capi/include/distillcw.h`.
Built libraries for Windows (x64) and macOS (Apple Silicon) are on the
[releases page](https://github.com/jl1nie/deepcw-distill/releases) from 0.4.2 on
(`distillcw-capi-*.zip` / `.tar.gz`: the shared and static libraries, the header, the
example, and the system libraries the static one needs; on Windows `x86-64-v3/` holds the
same libraries built for CPUs with AVX2 and FMA, 10% faster, which do not start on older ones:
load them when `IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE)` says so); or build
them:

```bash
cd apps/distillcw
cargo build --release -p distillcw-capi
# target/release: libdistillcw.so / .dylib (Windows: distillcw.dll with distillcw.dll.lib),
# and the static libdistillcw.a (Windows: distillcw.lib); with the static library link the
# system libraries too (macOS: -lSystem -lc -lm; `cargo rustc --release -p distillcw-capi
# --crate-type staticlib -- --print native-static-libs` lists them for your platform)
```

```c
#include "distillcw.h"

dcw_model *m = dcw_model_builtin(1);          /* H0b in int8 */
dcw_rx *rx = dcw_rx_new(m, 48000);            /* your sound card's rate */
dcw_model_free(m);                            /* the receiver keeps its own reference */
dcw_rx_set_filter(rx, 700, 500);              /* the radio's CW filter: pitch, width */
/* Skimmer mode by default; or dcw_rx_set_single(rx, 700) for one station */

/* in a worker thread, for every block of audio, without gaps: */
dcw_rx_push(rx, samples, n);
dcw_char ev[64];
size_t k;
while ((k = dcw_rx_poll(rx, ev, 64)) > 0)
    for (size_t i = 0; i < k; i++)
        /* ev[i].channel, .freq (Hz), .t (s of audio pushed), .prob, .text (" " = word gap) */;
```

| Function | What it does |
|---|---|
| `dcw_model_builtin`, `dcw_model_load`, `dcw_model_free` | the model, built in or from a `.dcwt`; int8 or float32 |
| `dcw_rx_new`, `dcw_rx_free` | a receiver for audio at any rate from 3200 Hz to 384 kHz |
| `dcw_rx_set_filter` | the radio's IF filter, so stations are looked for only inside it |
| `dcw_rx_set_skimmer`, `dcw_rx_set_single`, `dcw_rx_set_single_auto` | a channel on every station, one held on a frequency, or the next station to appear |
| `dcw_rx_set_tx_detect` | our own transmission detected in the audio (default on; off for an SDR) |
| `dcw_rx_set_deaf` | characters sent while we could not hear are dropped (section 4) |
| `dcw_rx_push`, `dcw_rx_flush`, `dcw_rx_time` | audio in; the end of a recording; the stream clock |
| `dcw_rx_poll` | the decoded characters, final, oldest first |
| `dcw_rx_channels` | the open channels: frequency, level, how long the carrier has been off |
| `dcw_rx_keying` | a channel's carrier: off for how long, and the station's unit, learnt from his copy as the S&P operator does (section 6; rough before an over has been copied) |
| `dcw_rx_peek` | the characters still to come once the carrier is off (section 6) |

- **Errors**: functions return NULL, 0 or -1 as the header says; `dcw_last_error()` gives
  the reason (per thread). A panic inside is caught and reported the same way.
- **Threads**: a model may be shared by receivers on any threads; a receiver must be used
  from one thread at a time. `dcw_rx_push` runs the model: never in the audio callback.
- **Memory stays bounded**: the receiver keeps no display data (waterfall, spectrogram,
  finished lines); characters not polled are kept up to 100,000.
- **Times** are seconds of audio pushed (`dcw_rx_time`): keep a map to your own clock, and
  give `dcw_rx_set_deaf` your transmissions in the same time.
- **The whole example**, `capi/examples/decode_wav.c`, decodes a WAV file and shows the peek;
  `cargo test -p distillcw-capi` runs the same through the functions (Skimmer and Single,
  the peek, deaf spans, errors, ten minutes of memory).

## 3. Time: where the delay comes from

- **The chunk.** The model runs once per 0.48 s of audio (32 spectrogram frames) and its top
  layer waits for the next chunk (the look-ahead). A character comes out once the chunk
  after it has been heard: **0.5-1 s after it was sent**, 0.77 s at the median for a
  station's last character [Search and pounce].
- **A word is not put out at once.** CTC may put a word's characters up to 0.8 s apart: the
  first letters of a call can be out while its end is still to come. Never take a word as
  complete because a character arrived; wait for the space (class 40), or for the station's
  carrier to stop (section 6).
- **Timestamps.** `CharEvent::frame` counts 30 ms output frames from the first sample pushed
  into that decoder. Behind `Engine`, `Channel::frame_time(frame)` gives the stream time
  with the channel filter's delay taken off. Keep one stream clock (samples pushed / 3200)
  and convert everything to it; do not use the wall clock.
- **Feed without gaps.** The decoders, the noise estimate and every time above assume a
  continuous stream. A dropped buffer shifts every later time and cuts a character. If your
  audio stops (the radio's network audio drops out), push zeros for the missing time rather
  than nothing.
- **The peek** (`StreamingDecoder::peek`, section 6) gives a station's last characters
  0.12-0.26 s after he stops instead of 0.5-1 s, without changing the decoder.

## 4. While you transmit

On a transceiver the receive audio stops while we send (the IC-705's network audio is
digital zero, with no sidetone) and comes back the break-in delay after our last element.

- **Keep the decoders running and never reset them at the end of a transmission.**
  `Engine` finds our transmission itself (the passband's floor 40 dB under its receive level,
  `Engine::band_floor`) and fills the gap with noise shaped like the receive spectrum
  (`Engine::fill_muted`), so the decoders hear on and know nothing of it. Feeding the silence
  as it is cost a quarter of the QSOs: 0.2.0's engine worked 132.6 and 86.3 QSO/h where
  0.3.0 works 176.2 and 122.6 (pileup and Single) [Our receiver muted while we send]. With an
  SDR or a remote receiver that hears the band all along, set `Config::tx_detect = false`.
- **Drop every character decoded from the time you were deaf**: from your first element to
  the break-in delay after your last. They are noise, or a caller's first elements cut.
  DistillCW's demo operator keeps the list of its sends and drops the characters timed
  inside them.
- **Keep the break-in delay short** (0.2-0.3 s). A caller starting inside it loses his first
  dot or two, and the rest reads as another letter, as surely as any (JJ5WB as OJ5WB, VK8M as
  UK8M); his correction is clipped the same way. At 0.5 s a sixth of the QSOs went and 6-7
  QSOs an hour were busted; marking such words "?" cost more than it saved
  [Our receiver muted while we send].
- **Nothing is heard while you send.** What you know of the pile is what you heard before
  your call. Plan around it (section 8).

## 5. CPU and threads

- **One decoder** needs about 1.5 ms of one desktop core per second of audio in float32, half
  that in int8 (the skimmer ran twice as fast). A single-station logger needs no tuning.
- **A skimmer** runs one decoder per open channel. In int8, the 90 runners of an ALL JA peak
  (176-191 channels open) ran 4.5 times real time on 3 threads of an Apple M5 [The contest's
  peak]. On x86-64 the int8 products and the SiLU use the best of AVX-VNNI, AVX2 and SSSE3 the
  CPU has, each checked against the plain ones at start-up (`DISTILLCW_SIMD=off|vnni|avx2|ssse3`).
  On a Ryzen 7 3700X five minutes of an 80-runner band took 28 s on 9 threads with AVX2, 32 s
  with SSSE3 [Speed on x86]; an Intel N100 is not measured.
- **Leave the logger a core.** `distillcw-skim` takes half the logical CPUs by default and
  never all of them (`--threads`): a logger on the same PC stalls when every core is busy. The
  C API starts no threads: each receiver runs on the thread that pushes to it.
- **Never run the model in the audio callback.** Queue the samples and push them from a
  worker; a callback that overruns drops audio (section 3). The skimmer spreads its
  sub-bands over threads; within one `Engine`, channels run in turn.
- **Share one `Model`.** It is read-only; every decoder holds only its own state (167 KB for
  H0b).
- Do not batch channels into one inference call, and do not skip quiet chunks: both were
  measured and save little [Speed: SIMD lanes, then the model in int8].

## 6. Knowing when a station has stopped

A caller who answers a CQ or a runner must act when the other station's over ends, and the
copy alone comes too late (section 3). What works:

- **Read his carrier, not the clock.** A fixed gate does not fit every speed: one unit is
  0.1 s at 12 wpm and 30 ms at 40. DistillCW judges his carrier at 5 ms from the channel
  filter (`Channel::fine`: power and the carrier's offset in Hz): his pitch (within 25 Hz of
  the channel), his level (within 6 dB of his recent level, following fading) and his unit.
  His unit comes from his own decoded overs (units in the text over the time between the
  first and last characters). A unit measured from the keying itself was fooled by a
  fluttery signal, whose dashes break up, and called a second early (`sp::his_keying`).
- **Use the meaning of the words.** After a word that ends an over (TEST after his call, his
  call after TEST, TU after a QSO) the over is over once his carrier has been off 1.5 units:
  longer than the gap inside a letter. Waiting for a letter gap (3 units) or a word gap lets
  the others in first; they start 0.1-0.3 s after him. With no such word, wait for a word gap
  (DistillCW: 10 units) and the confirmed copy.
- **Then peek.** Once his carrier is off, `StreamingDecoder::peek()` completes the pending
  chunk and the look-ahead with the channel's quietest recent frames, on a copy of the
  model's state, and returns the characters the decoder would put out if nothing followed.
  Keep only those before `heard_end_frame()`. The decoder itself is unchanged; the final
  copy follows 0.5-1 s later. Over 9163 frames the peek was never a wrong prefix of the
  final copy [Search and pounce].
- **A start is not the word.** `TES` is not yet `TEST`, `NA9` is not yet `NA9F`: a peek or a
  partial copy that matches only the beginning of an expected word must wait for the rest.

With the peek DistillCW called 0.26 s after a runner stopped (median), as fast as a human
model that sends 0.1-0.3 s after the word it expected; without it 0.94 s.

## 7. Trusting a copy

- **Confidence.** Each character has its probability (`CharEvent::prob`, `Line::conf` in
  percent). DistillCW's picker answers a call only when every character is at least 70%
  (Skimmer) or 50% (Single), and the window greys out characters under 60%.
- **Guessing beats asking.** A wrong call costs the station one over to send his call back;
  `AGN?` costs a whole round. A stricter picker traded each wrong pick saved for about four
  `AGN?` and lost QSOs [Why the app miscopies and asks again].
- **The errors are of a few kinds**: a letter one element off or added, the end of a call cut
  (picked 0.3-0.7 s before the station stopped), the first letter lost, a word run into the
  call (`TJL8YP`). Most wrong picks had a median confidence of 68-81%. Check what you can:
  - **Is it a call that can call you?** In the ARRL DX from Japan only W/VE can; DistillCW
    rejects the rest (`contest::is_wve`), which took a third of the wrong picks away.
  - **Does the exchange fit the call?** A state is taken when it is in the contest's list and
    fits the call area with a report, is 90% sure with a clean `5NN`, or comes twice; else
    `ST?` (`contest::fits_call`). The wrong states fell from 5 in 10 runs to 2 in 30.
  - **Known calls.** A list of active calls (super check partial) is the obvious next check;
    DistillCW's demo does not use one.
  - **Split words.** Copy runs words together (`TUW1XX`, `3LZ5NN`): look for the known call,
    `TU`, `5NN` inside a word, not only as whole words.
- **Your own call in an answer** is often copied with a junk letter in front or one letter
  off. Take it as yours when it ends with your call (2 letters more at most), is one letter
  off (4 letters or more), or has 3 letters of it in a row; then send your call again with
  the exchange so he can correct it. Without this a third of the answers to us went unread
  (83 of 238).
- **Log only on an acknowledgement.** Log on `TU`, `R` or `QSL`; anything else after your
  exchange may be his call sent back to correct yours. Taking any word as the
  acknowledgement nearly doubled the busted QSOs [A partial call answered with the call and
  the exchange].

## 8. Search and pounce

Measured in DistillCW's S&P demo (ARRL DX from Japan, a W/VE runner at a time, 0-5 other JA
callers spread ±150 Hz) against a human model and an oracle under the same conditions
[Search and pounce]. The decoder with the peek reaches 51 QSO/h against the human model's
61; without the peek 44. We arrive from a spot anywhere in the runner's CQ-QSO cycle and
zero-beat him; a machine working alone finds him by his call and zero-beats him itself, and
does as well (55). Not simulated: the spot's delay, runners that have moved, which spot to go
to. What made the difference, largest first:

1. **The peek** (section 6): 51 against 44 QSO/h; 1.8 times the QSOs (49.7 against 27.3) when the
   runner began his CQ as we arrived, so that the final copy also came late for his first CQ.
2. **Read your own call loosely, and keep waiting while there is signal** (section 7):
   answers given up on fell from 50 to 17.
3. **Let his words decide, not silence**: call once his call is out, whoever else is calling. Waiting
   for silence gave 43 QSO/h where this gave 55 (2026-12-23, a later demo than the figures above).
   After `TU` alone wait a word gap, longer only while the start of his call is being read.
4. **Call only once his call has been heard.** TEST alone may be the start of `TEST W1XX` in
   a new runner's first CQ; a fifth of the calls went out while he was not listening. `TU`
   alone after a QSO does invite.
5. **Take the known call from damaged copy**: run into the word before (`TUW1XX`) or with its
   start lost (`9LLC` for WY9LLC).
6. **Act on what is needed, not on timers.**
   - Send `5NN` and your exchange only with your call and his report read; on anything less,
     wait for his over to have surely ended on the final copy, then `AGN?`. Sending `AGN?` at
     the word gap after your call (before his report) happened 45 times in 3 hours, now 2-5.
   - Another's call followed by `5NN` tells at once that he answered someone else: get ready
     for his next CQ.
   - After a QSO, move on once his `TU` has been heard, not before.
   - Give up on an answer only when nothing has been heard for a while (DistillCW: 4 s after
     your call and 3 s of no signal, 12 s in all): a long call from another may still be on
     the air.
7. **Pitch.** The runner loses calls that overlap within about 40 Hz; callers who are clear
   are taken first. Call away from the callers you heard. Because nothing is heard while you
   send, a map of the pile made from your receiver is full of holes: DistillCW's (carrier
   peaks counted in 5 Hz bins, calling where the fewest were within 60 Hz) gave 41.3 QSO/h
   where the true pitches of the last round's callers gave 47.3. It is a weak lever next to
   the timing above.
8. **Finding him.** Zero-beat the runner (by ear, or the rig's CW auto-tune) and put the
   channel on your pitch. Without an operator, a spot's frequency is rounded to 0.1 kHz, so
   he is up to 50 Hz off, among his callers: find him by his call, as an ear does. Decode every
   station within 70 Hz, keep the one whose copy holds the spotted call (or a W's exchange),
   then retune the rig to zero-beat him. DistillCW found 98% of runners this way, 8 s after
   arriving (median), and made 55 QSO/h against 51 zero-beaten by ear. Without the retune it
   made 48: the callers on his far side sat on the IF filter's skirt, missing from the pile
   map. Picking the carrier keyed most (he sends more than any caller) did worse still: callers
   were taken for him and weak runners missed.

The human model hears only what the receiver heard, as the machine does; but it never tires,
and its copy is that of a skilled operator (to −15 dB in 2500 Hz at 20 wpm). The remaining
gap is mostly weak runners (−9 dB and under) whose call the decoder does not read.

## 9. Running (CQ)

From the pileup and contest demos [Pileup demo; A contest run].

- **End a caller's word on a quiet channel.** While waiting for calls, a word also ends once
  its channel has been quiet 3 dits (at least 0.2 s): you answer 0.6 s after the call ends
  instead of 1.3 s (+7 QSO/h). Not in the exchange: a call sent back (`PY4ASY`) ended early as
  `PY4A` and confirmed the wrong call.
- **Answer a partial call.** With 2 characters or more right in a row the station answers
  `0ZK?` with his whole call and exchange; wait for that whole over.
- **Prefer the earliest sure, clear call**: 97% or more, nothing within 60 Hz at the time, no
  similar reading beside it. A caller gains nothing by calling twice.
- **What is left is the copy of calls with another caller within 60 Hz.** Every picker rule
  trades a wrong call for an `AGN?`; to do better the decoder must read those better.

## 10. Checking your program

- **Same text as the reference.** `cargo run --release -p distillcw-core --example
  decode_wav -- h0.dcwt recording.wav` decodes one station; your decoder should give the same
  text.
- **The demos.** `distillcw-cli --demo MIN [--contest]` runs the pileup and contest operators
  on a simulated band with a muted receiver; `core/examples/sp_run.rs MIN SEEDS
  oracle,human,peek,confirmed` the S&P race. Compare against the oracle (perfect copy) and the
  human model on the same seeds; differences under ±4 QSO/h between code versions are the
  random paths.
- **Traces.** `DISTILLCW_SP_TRACE=1` (each S&P decision with what was read),
  `DISTILLCW_PICKTRACE=1` (each pick), `core/examples/peek_latency.rs` (how soon the last
  character comes out).
- **Before you trust a simulated result, check its conditions**: who hears what and when,
  how each side reacts, what the other stations do. Several of DistillCW's early figures were
  the simulation's assumptions, not the decoder's.

## License

MIT. The model is distilled from DeepCW ([e04/deepcw-engine](https://github.com/e04/deepcw-engine),
MIT); please credit both.
