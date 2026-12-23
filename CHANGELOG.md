# Changelog

[日本語](CHANGELOG.ja.md)

Releases of DistillCW (the app, the contest skimmer, the C API and the model files) and of the
CoreS3 firmware. Measurements and their history are in [results.md](docs/en/results.md); how
the models were made is in [training.md](docs/en/training.md), section 4.

## DistillCW 0.4.3 (2026-12-23)

Same model (H0b). The demo is closer to a real contest, after a user's report from the band.
The decoder is the learnt model; the picker that chooses whom to answer and the operator's
rules are written by hand, and these are what changed.

- **Other run stations nearby** (contest demo): three other JA stations run 80-400 Hz from our
  frequency, now and then answered by W/VE stations, some of them the same ones that call us.
  The operator leaves a station that sends CQ/TEST or a call that is no contact for us (a JA),
  and a background skimmer over the passband remembers where those stations run, as a runner
  hears the band around him: a W/VE call heard on such a frequency is calling that station.
- **Contest Run answers more callers**: a caller copied by the skimmer that runs beside the single
  decoder is answered too, not only the one the single decoder is on, and the decoder stays with the
  station we answer while we send. Fewer calls are misread: one whose last letters are still to come
  is waited for, and what cannot be a W/VE call is not answered. 121 QSOs an hour (the modelled
  human 123).
- **Callers that do not spread out on AGN?**: each caller has habits of its own (how fast it
  calls, how keen it is) and calls again round after round, so a pileup stays a pileup.
- **Dupes**: 1% of the stations worked call again 1-10 minutes later; they are worked as any QSO
  and not counted.
- **Search and pounce on a band**: 60 W/VE runners on 7.000-7.045 MHz, each running all along
  with 1-5 JA stations calling him. We go from a spot to the nearest one not worked, and the
  band moves with us: his neighbours and their callers change from runner to runner. The
  runner always sends TU after a QSO (`TU W1XX TEST`, `TU W1XX`, `TU`); we complete his call
  from parts heard over several overs when fading cuts it, learn his state from his QSOs with
  others and the word his overs end with, as an operator who listens before calling does. The
  frequency we are on and our call's pitch from his (his pitch, or 40 Hz or more from the callers
  heard while he listened, within 60 Hz: a strong runner's keying no longer looks like a pile)
  are shown. Runners hear through a 250-500 Hz filter and are no louder than +15 dB.
- **The web version plays sound in Firefox and on iPhone** (with the ring/silent switch on, too),
  and from the first tap when the demo starts by itself.
- **Stations at once** (⚙): the least and the most stations calling at the same time in each demo
  (Pileup 1-10, Single 1-3, Contest Run 1-5, S&P 1-5 other JA stations), and in S&P how many more
  runners are put 100-250 Hz from the one you go to (1-2). Measured figures are for the
  command line's settings, not these.
- **Contest numbers**: the other JA stations send their power in the forms used on the air (`ATT`,
  `1TT`, `KW`, `5TT`, `2TT`, `5T`, ...), one in ten with `599`; yours is set in ⚙ My power.
- **S&P answers a misread call**: an answer to `JL1NHEE` was taken for another station's; four or
  more letters of your call in a row (all but two of them) now count as yours, and your call is
  sent with the exchange to set it right. So does a call whose letters were cut in the wrong places
  (`JL16E`: the same dots and dashes but one) or whose end alone is left before the 5NN, and an
  answer that comes late is waited for while it is being sent.
- **S&P corrected**: the other callers are heard (most were cut off before they began), we no longer
  call while the runner is still sending, and a runner left without a QSO is not gone back to for 3
  minutes. The runner's call, known from the spot, is confirmed by the letters heard of it. A
  state that does not fit the call's area waits for the decoder's final copy. The modelled human now hears the same noise, is told no more than
  the app and has an ear set from published measurements ([results.md](docs/en/results.md)).
- **S&P calls whatever the others do**, as one does in a pileup: it calls once the runner's call is
  copied, and does not wait for the other callers to fall silent. They do the same, and the runner
  hears the rest of a call begun over the end of his own. 55 QSOs an hour (the modelled human 65).
- **The S&P band is more real**: 15 JA stations run too (no contacts), the runners nearby have
  callers of their own and may answer you, the strongest of those heard together is called, a
  station that cannot be copied is left after 15 s, and nobody stays silent for the first half
  minute.
- **JA callsigns as issued**: two-letter suffixes only with JA, 7K-7N only with 1-4, in every demo.
- A caller in the demo no longer sends over himself now and then, which also stopped parts of the
  window from updating. The demo's results are the same every time for the same seed.
- **`distillcw-fake-spyserver` is as busy as the peak hour**: 120 runners, 6 CQs in 10 answered by
  1-4 callers (`--runners`, `--answer`).

## DistillCW 0.4.2 (2026-12-22)

Same model (H0b).

- **A C API for loggers** (`distillcw-capi-*` in the release: `distillcw.dll` /
  `libdistillcw.dylib`, static libraries, `distillcw.h`, an example) and a guide to building the
  decoder into a logger or another real-time program ([integration.md](docs/en/integration.md)).
- **The decoder's peek**: a station's last characters 0.2 s after he stops instead of 0.5-1 s,
  from a copy of the model's state with the missing audio taken for noise.
- **A search-and-pounce demo** (Contest → S&P in the app): we tune from one W/VE runner to the
  next and call him as his CQ ends, against 0-5 other JA callers. We arrive from a spot anywhere
  in his CQ-QSO cycle and zero-beat him; working alone (`sp_run … alone`), the machine finds him
  by his call among the stations within 70 Hz and zero-beats him itself. 51.3 QSOs an hour with
  the peek, 55.3 alone, against 61.0 for a modelled human.
- **The contest skimmer 2.5 times as fast on x86**: five minutes of the synthetic ALL JA band in
  26 s on 9 threads of a Ryzen 7 3700X (0.4.0: 112 s), 30 s without AVX2 (on Atoms without AVX2
  0.4.1 had been slower than 0.4.0), with the same spots. Threads take the busiest sub-bands
  first; int8 products in SSSE3, AVX2 and AVX-VNNI, chosen at run time; SiLU, softmax, GLU and
  the filters in SIMD. The Windows zips also hold an x86-64-v3 build (`distillcw-skim-v3.exe`,
  `x86-64-v3/`), 10% faster on CPUs with AVX2 and FMA. The skimmer takes half the logical CPUs
  by default and never all of them, so a logger on the same PC keeps running.

## DistillCW 0.4.1 (2026-12-21)

Same model, now run in int8 in pure Rust by every program (distillcw-tiny, the CoreS3's
engine): no ONNX Runtime, the app's program 16.6 MB instead of 43.7 MB, the same demo QSOs and
spots as before. The contest skimmer is 5 times as fast as 0.4.0's (SIMD lanes, then int8):
five minutes of the synthetic ALL JA band in 31-34 s on 9 threads, the int8 products in AVX2 on
x86 CPUs that have it.

## DistillCW 0.4.0 (2026-12-21)

Same model.

- Strong stations (+20 dB and up) are copied right: the app had taken a station keying over a
  quarter of the time for the receiver's passband and its word gaps for our own transmission.
- New: `distillcw-skim`, a contest skimmer for the whole 40 m band from a SpyServer, with spots
  to a logger over telnet, and `distillcw-fake-spyserver`, a synthetic ALL JA band to try it. On
  five minutes of that band every runner was spotted (89 of 89), 4 of 376 spots busted.

## DistillCW 0.3.0 and CoreS3 firmware 0.2.0 (2026-12-19)

Same model.

- The app tells our own transmission from the receiver's passband falling 40 dB (the IC-705's
  network audio is silent while it sends) and plays the band's noise to its decoders in the gap,
  so the band's return is not read as a character.
- The demo mutes our receiver until the break-in delay after we send, as a rig does, so its QSO
  rates are lower than 0.2.0's and depend on that delay: 176 QSOs an hour in the pileup and 123
  in Single (0.2.0's 182 and 124 were measured with the band heard while we sent).
- CoreS3 firmware 0.2.0 copies both sides of a QSO within 100 Hz of where it is tuned, and the
  first caller after our CQ, without a tap.

## DistillCW 0.2.0, model H0b; CoreS3 firmware 0.1.0 (2026-12-18)

- **Model H0b**: `st120la` with 2 past chunks, trained on long clips of several transmissions,
  then on carriers and on fading with flutter. It reads continuous audio without the reset
  after silence (on the simulated QSO corpus 17.8% CER against 29.9% for the app's earlier
  `st120la`, which needed the reset), no longer loses the start of an over that follows another
  by a few seconds, seldom reads a tune-up carrier as `0`, and reads weak faded signals better.
- In the demo, against 0.1.0 on the same seeds, 20.6 more QSOs an hour in the pileup and 19.8
  more in Single mode, about half from the new picker and half from the model in the pileup.
- CoreS3 firmware 0.1.0 (preview): model S1b on an M5Stack CoreS3, copying the station tuned on
  an IC-705 over Wi-Fi ([cores3.md](docs/en/cores3.md)).

## DistillCW 0.1.0, model st96la_c (2026-12-12)

The first release: the app for Windows (macOS added on 2026-12-13) with the streaming student
st96la_c. Its model files stay on the
[0.1.0 release](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.1.0) and in
this repository as `apps/distillcw/models/st96la_c_stream.onnx`.
