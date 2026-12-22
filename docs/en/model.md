# Using the model in your own program

[日本語](../ja/model.md)

This guide is for developers who want to decode CW with the distilled model (H0b, the one
every DistillCW program has run since 0.2.0; or 0.1.0's st96la_c) in their own software. The model is a standard ONNX file: anything that runs ONNX Runtime can
use it (Python, C/C++, C#, Rust, Java, JavaScript). DistillCW itself runs the same weights as a
`.dcwt` file in int8, in pure Rust (section 5); a logger can also take the whole receiver as a
C library ([integration.md](integration.md)). What the model does not do for you —
the spectrogram, the noise estimate, the streaming state and the CTC decoding — is
described here precisely enough to reimplement, and two reference implementations exist:

| Reference | Language | What it covers |
|---|---|---|
| `scripts/stream_decode.py` | Python (numpy + onnxruntime only, 200 lines) | One station, streaming |
| `apps/distillcw/core` (`distillcw-core`) | Rust (pure Rust by default: the `.dcwt` form, float32 or int8; ONNX with the optional `ort` feature) | The same decoder, plus resampling, channel filters, a skimmer, the picker and the peek |

Both give the same output; `cargo test -p distillcw-core` checks the Rust port against the
Python one.

Putting the decoder into a real-time program (a logger, a skimmer): delay, transmitting,
CPU, how far to trust a copy, and the operating rules that mattered are in
[integration.md](integration.md).

## 1. Which file

The ONNX files are on the
[DistillCW release page](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.4.2)
(every release since 0.2.0 carries the same H0b),
each with a `.json` metadata file that must stay next to it. 0.1.0's model, st96la_c, is on the
[0.1.0 release page](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.1.0)
under the same pattern of names, and everything in this guide applies to it as well.

| File | Use it for |
|---|---|
| `h0b_stream.onnx` | **Live decoding.** Takes 0.48 s of spectrogram at a time and carries state between calls (also in this repository as `apps/distillcw/models/model_stream.onnx`). |
| `models/s3/h0/h0.dcwt` (in this repository) | The same checkpoint for `distillcw-core` and `distillcw-tiny` (pure Rust, float32 or int8; batch norms folded). What the DistillCW programs build in. |
| `h0b.onnx` | Decoding a whole recording (up to about 12 s) in one call. Same inputs and outputs as DeepCW's `model.onnx`. Read section 8 before using it in place of DeepCW. |

| | H0b | st96la_c | DeepCW (for reference) |
|---|---|---|---|
| Parameters | 0.96 M | 0.92 M | 3.6 M |
| Delay | up to about 1 s (0.48 s chunk + 0.48 s look-ahead) | the same | a 12 s window, about 2–3 s in practice |
| Streaming state | 41,703 values (167 KB) | 196,519 values (786 KB) | — |
| Reset after silence (section 4) | not needed | needed | — |
| CPU | about 1.5 ms per second of audio, one thread | about 1.9 ms | — |
| Strong signals (+20 dB, 300 clips), clips misread | 1 (one letter dropped) | 0 | 0 |
| Weak signals, character error rate at −15 / −16 dB | 14.0% / 26.1% | 16.0% / 27.2% | 19.7% / 42.3% |
| Wanted station's call right, 3 / 6 / 10-station pileup through a 50 Hz channel | 93.7 / 87.5 / 76.0% | 88.4 / 82.3 / 77.1% | 72.6 / 78.1 / 59.4% |

SNR here is the clip's mean signal power against noise in 2500 Hz, as in DeepCW's README.
All measured on 2026-12-18 with the same code, one 12 s window per clip. More results:
[results.md](results.md).

## 2. The contract

Everything below is also in the `.json` metadata; read it from there rather than
hard-coding it.

| Item | Value |
|---|---|
| Audio | mono, 3200 Hz, float |
| STFT | 256-point FFT, periodic Hann window of 256, hop 48 (15 ms) |
| Bins | FFT bins 32–96 inclusive, i.e. 400–1200 Hz, 65 bins of 12.5 Hz |
| Normalisation | `log1p(magnitude / noise)` (`noise_q90_log1p`, section 3) |
| Input | `spectrogram`, float32 `[1, 1, T, 65]` (T = 32 for the streaming model) |
| Output | `log_probs`, float32 `[1, T', 42]`: log-softmax over 42 classes, one frame per 30 ms (`output_time_stride` 2) |
| Classes | 0–40: `, . / 0–9 ? A–Z` and the space (`chars` in the metadata); 41 is the CTC blank (`blank_index`) |

The model reads only 400–1200 Hz, and it was trained on tones between 450 and 1150 Hz.
Keep the station's pitch near the middle; DistillCW moves every station to 800 Hz first
(section 6).

Prosigns come out as two letters (`BK`, `KN`, `AR`, `SK`): the model has its own classes for
them inside, and the export folds them back into the 42 classes above.

## 3. The spectrogram

1. **Resample to 3200 Hz.** Low-pass below 1600 Hz first (DistillCW uses 1500 Hz), and do not
   interpolate the low-passed signal linearly onto the 3200 Hz grid: from 8 kHz that leaves an
   image of a strong tone f at 1600 − f Hz (−30 dB for 900 Hz), enough to make the model read
   garbage. DistillCW evaluates the filter at each output instant from a table of phase
   filters (`distillcw_core::resample`).
2. **Frames.** Frame *i* is centred on sample *i*·48: it covers samples
   [*i*·48 − 128, *i*·48 + 128). For live audio, treat the 128 samples before the start as
   zeros. (Training padded each clip by reflection at both ends, like
   `torch.stft(center=True, pad_mode="reflect")`; do the same when you give a whole
   recording to the whole-window model.) A frame can be made once 128 samples past its
   centre have arrived.
3. **Magnitude.** Multiply by the periodic Hann window, `w[n] = 0.5 − 0.5·cos(2πn/256)`,
   take the FFT and keep `|X[k]|` for k = 32…96. Magnitude, not power, and no log yet.
4. **Noise level.** Collect the magnitudes of every bin over the **past 6 s** (400 frames,
   including the chunk about to be decoded). Then

   ```
   q     = the 0.9 quantile of those values (sorted, index floor(0.9·(n−1)))
   noise = max(q / 2.145966, max_value · 1e-3, 1e-5)        # 2.145966 = sqrt(−2·ln 0.1)
   ```

   Update it once per chunk, before running the model. (Training normalised each whole
   clip at once, and also with this rolling past-6 s estimate, so both work; live decoding
   must use the rolling one.)
5. **Input.** `x = log1p(magnitude / noise)`.

## 4. Streaming

The streaming model is called once per chunk of 32 spectrogram frames (0.48 s) and returns
16 output frames. Everything it remembers is passed in and out explicitly, so the ONNX file
has fixed shapes.

- **Inputs**: `spectrogram` `[1, 1, 32, 65]`, then one tensor `in_<name>` for every
  `<name>` in `state_names` (shapes in `state_shapes`).
- **Outputs**: `log_probs` `[1, 16, 42]`, then `out_<name>` for every state.
- **Start**: every state is all zeros.
- **Each call**: feed back each `out_<name>` as the next `in_<name>`. The state includes
  attention keys and values for the past 160 encoder frames (4.8 s), convolution history and
  validity masks. Treat them as opaque.
- **Look-ahead**: with `lookahead_chunks` = 1, the top layer waits for the next chunk.
  The first call returns nothing useful: **drop its `log_probs`**. From then on, the output
  of call *n* belongs to the chunk fed at call *n* − 1. Count output frames only from the
  first kept output: output frame *j* is then centred at about *j* · 0.03 s of audio.
- **End of the audio**: push 1.5 s of zeros so the last chunk and its look-ahead run.

### Greedy CTC decoding

For each output frame take the class with the highest log-probability. Emit its character
when it is not the blank and differs from the previous frame's class; keep the previous
class across chunks. The space (class 40) is a word gap.

**Confidence**: `exp(log_prob)` of the emitted class at the frame where it was emitted. It
is a useful ranking: the DistillCW picker answers a call only when every character is at
least 0.7 (skimmer) or 0.5 (single), and the app greys out characters below 0.6.

### Reset after silence (st96la_c and older models only)

H0b does not need this section: its stacked context is 7.4 s, within its training clips.
With st96la_c (and the app's `st120la` before 2026-12-17), after a few seconds of noise alone
the model stops decoding even strong signals that follow. This is a property of the model, not of the streaming code: its stacked attention
context (22.8 s for st120la) is longer than its training clips (up to 12 s, each from a
zero state), so on long audio it runs in states training never reached
([training.md](training.md), section 3). Every decoder that runs the released models
(st96la_c, and the app's `st120la` before 2026-12-17) on live audio must therefore reset.
Models whose stacked context is within 12 s (2 past chunks with 4 layers: 7.4 s, such as the
app's current model) do not need it; `needs_idle_reset` in `scripts/stream_decode.py` computes
this from the model's `.json` (the app does the same and skips the reset for such a model):

1. Count output frames since the last non-space character.
2. When that exceeds **4 s** (133 frames), set every state back to zeros, then run the last
   **2 chunks** of spectrogram again (with the look-ahead, the first of the two is dropped
   again). This recovers a character that started just before the reset.
3. Keep the noise estimate; rewind your output frame counter by the replayed frames so
   timestamps stay right.

`StreamingDecoder.reset()` in `scripts/stream_decode.py` is the reference (25 lines).

## 5. Minimal examples

### Python

`scripts/stream_decode.py` needs only numpy and onnxruntime. Copy it, or import it:

```python
from stream_decode import StreamingDecoder          # scripts/stream_decode.py

d = StreamingDecoder("h0b_stream.onnx",             # reads h0b_stream.onnx.json too
                     reset_after_s=None)             # H0b needs no reset; 4.0 for st96la_c
for block in audio_blocks_at_3200_hz():              # float32, any block size
    new_text = d.push(block)
    if new_text:
        print(new_text, end="", flush=True)
d.flush()
print(d.result())
```

From the command line:

```bash
python scripts/stream_decode.py h0b_stream.onnx --wav recording.wav   # resets only for a model that needs it
```

### Rust

`distillcw-core` is not on crates.io; use it as a git or path dependency.

```toml
[dependencies]
distillcw-core = { git = "https://github.com/jl1nie/deepcw-distill", branch = "main" }
```

```rust
use distillcw_core::{decoder::{Model, StreamingDecoder}, resample::Resampler, wav::WavReader};

let model = Model::load("h0.dcwt")?;                     // models/s3/h0/h0.dcwt (H0b); Model::load_as(path, false): int8
                                                          // an .onnx needs the `ort` feature
let reset = model.meta.needs_idle_reset().then_some(4.0); // None for H0b, 4 s for st96la_c
let mut dec = StreamingDecoder::new(model, reset);
dec.events = Some(vec![]);                                // optional: each character's time and probability
let mut wav = WavReader::open("recording.wav")?;
let mut rs = Resampler::new(wav.sample_rate as f64);      // any rate to 3200 Hz
loop {
    let block = wav.read(0.1)?;
    if block.is_empty() { break; }
    print!("{}", dec.push(&rs.process(&block))?);
}
dec.flush()?;
for e in dec.events.take().unwrap_or_default() {
    println!("{} at {:.2} s, p = {:.2}", e.ch, e.frame as f64 * 0.03, e.prob);
}
```

The whole program is `apps/distillcw/core/examples/decode_wav.rs`:

```bash
cd apps/distillcw
cargo run --release -p distillcw-core --example decode_wav -- ../../models/s3/h0/h0.dcwt recording.wav
```

One `Model` can be shared by any number of decoders (`Arc`). For a whole band, use
`engine::Engine`: it finds the signals, opens a channel filter on each, keeps them tuned
and runs one decoder per channel (`apps/distillcw/cli/src/main.rs` shows how).

### Other languages

From C, C++, C# or anything that calls a C library, the C API (`distillcw.h`,
`distillcw-capi-*` on the release page) gives the whole receiver, model built in: see
[integration.md](integration.md). With ONNX Runtime in any language, the work is: the spectrogram (section 3), the state loop
and look-ahead (section 4), greedy CTC, and the reset. Check yours by decoding the same WAV
with `scripts/stream_decode.py`: the text should match exactly, and the log-probs closely
(the Rust port stays within 0.01).

## 6. More than one station

The model decodes **one station at a time**. Other signals inside 400–1200 Hz leak into its
output. For several stations, or a crowded band, give every station its own decoder and put
a channel filter in front of each one, as DistillCW does:

1. Find the keyed signals (DistillCW: a 10 Hz-resolution spectrum every 0.5 s, peaks 6 dB
   over the median).
2. For each station at *f*: mix *f* down to 0 Hz, low-pass with a linear-phase FIR of
   half-width 25 Hz (a 50 Hz-wide channel), mix up to 800 Hz. Keep the oscillator phases
   continuous so *f* can follow drift between blocks (AFC).
3. Feed the result to that station's `StreamingDecoder`.

`core/src/steer.rs` (the channel filter, 80 lines) and `core/src/engine.rs` (detection, AFC,
channel lifetime) are the reference. The model was trained with this channel in the loop,
so its output is best through it, also for a single station.

## 7. Small devices

H0b's streaming state is 41,703 float32 values (167 KB), three quarters of it the attention keys
and values of 2 past chunks (4 layers × 2 × 4 heads × 32 frames × 30); st96la_c's is 196,519
(786 KB: 6 layers, 160 frames). The weights are 0.96 M parameters (3.8 MB as float32, about
1 MB as int8). One decoder needs about 1.5 ms of one desktop core per second of audio, so CPU
is rarely the limit on a PC; on a microcontroller both matter. The M5Stack CoreS3 runs a
narrower model of the same family, S1b (`st96x4`, 0.63 M parameters), in int8 on its two
cores ([esp32.md](esp32.md), [cores3.md](cores3.md)).

## 8. Using it in place of DeepCW's `model.onnx`

`h0b.onnx` (and `st96la_c.onnx`) has the same input and output as DeepCW's `model.onnx`, so
deepcw-engine's examples and other programs built for DeepCW accept it. But the model is
**causal**: it sees
only the past and the next 0.48 s, so its characters come out up to about 1 s later than
DeepCW's. Code that cuts audio into windows and stitches the posteriors on DeepCW's timing
loses the characters near the end of each window and of the recording (`CQ CQ DE JA1ABC`
comes out as `CQ CQ DE JA`; the same WAV through the streaming model reads it all). Use the
streaming model for decoding.

## 9. License

MIT, like this repository. The model is distilled from DeepCW
([e04/deepcw-engine](https://github.com/e04/deepcw-engine), MIT); please credit both.
