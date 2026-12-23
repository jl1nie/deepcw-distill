# DistillCW: user guide

[日本語](../ja/app.md)

DistillCW decodes CW from your receiver's audio. In **Skimmer** mode it decodes every signal
in the passband at once, each on its own channel; in **Single** mode it follows one station.
A **picker** suggests whom to work in a pileup. The app only listens: it does not key your
transmitter or control the radio.

## 1. Install

Download from the
[release page](https://github.com/jl1nie/deepcw-distill/releases/tag/distillcw-v0.4.3).

| System | File | Notes |
|---|---|---|
| Windows 10/11 (64-bit) | `DistillCW.exe` | Runs as it is; nothing to install |
| | `DistillCW_<version>_x64-setup.exe` | Installer (Start menu entry, uninstaller) |
| macOS on Apple Silicon | `DistillCW_<version>_aarch64.dmg` | Intel Macs are not supported |
| Linux | — | Build from source (section 10) |

The model is built into the program; there is nothing else to download.

**In a web browser**: [the web version](https://jl1nie.github.io/deepcw-distill/) runs the same engine and model with nothing
to install (Chrome, Edge or Firefox on a PC; about 4 MB is loaded once). It copies what the
app copies: over three hours of the pileup demo it logged the same QSOs, character for
character. What differs:

- **Sound card**: the browser asks once whether the page may use the microphone; then choose
  the receiver's input. Echo cancelling, noise suppression and automatic gain are turned off.
- **WAV**: any sound file the browser can open (WAV, MP3, FLAC, …). Open it again after
  reloading the page: the browser does not keep it.
- **Audio output**: the output device can be chosen in Chrome and Edge only; elsewhere the
  system default plays.
- **Demo**: the callers have made-up calls (the app takes real ones from JTDX's
  `ALLCALL7.TXT` when it is installed).
- The settings are kept by the browser, apart from the app's.

**macOS**: the app is not notarized. After copying it to Applications, clear the quarantine
flag once in Terminal:

```bash
xattr -dr com.apple.quarantine /Applications/DistillCW.app
```

The first time you use a sound card, macOS asks for microphone permission; allow it, or
the app hears nothing (System Settings → Privacy & Security → Microphone).

## 2. Connect your receiver

DistillCW listens to a sound input: the USB audio of a modern transceiver, or a sound card
fed from the receiver's audio output.

- **Mode and filter**: CW (or USB) with the CW filter you would use by ear. A 500 Hz filter
  suits a pileup; a wider one (up to about 2.4 kHz) lets the skimmer see more of the band.
- **Pitch**: the app hears 300–1200 Hz by default and up to 1550 Hz at most (⚙ → Band). Set
  the receiver's CW pitch inside that range, e.g. 600–800 Hz.
- **Level**: keep the audio well below clipping and keep AGC on. The decoder adapts to the
  noise level by itself; there is no level control in the app.
- Any sample rate works; the app converts the audio to 3200 Hz.

## 3. Quick start

1. Choose the input at the top left: **Sound card** (pick the device in the list next to
   it), **WAV** (Open… a recording), or **Demo** (section 6).
2. Press **▶ Start**.
3. Choose **Skimmer** or **Single** at the top right.
4. Watch the waterfall; the decoded text appears in the Channel and Log panels.

WAV files and the demo can play faster (the speed buttons); you hear them only at 1×.

## 4. The two modes

### Skimmer

The app opens a channel on every keyed signal it finds in the band, keeps each one tuned
(AFC) and decodes them all in parallel. A channel closes after 20 s without its signal. Use
it to watch a pileup or a busy band.

### Single

The app listens to the whole band, locks onto the first station to appear (the strongest,
if several start together), follows it, and decodes only that one through a 50 Hz filter.
When that station's over ends (its carrier off for 1.2 s) and someone else is sending, it
moves to them (the strongest), so it follows a QSO or a pileup from over to over; with no one
else on, it keeps the station, and lets go after 5 s of silence. **Click the waterfall** to
pin one frequency instead.

When you transmit, the app sees it in the receiver's audio, with nothing to press: the
receiver is muted (over the IC-705's network audio, to silence), so the noise floor in the
receiver's passband falls 40 dB or more. While it is muted, the app plays the band's noise
into its decoders in place of the silence, so they go on as if they heard the band and do
not mistake the return of the band for a signal. While you send it keeps the station; if it had just moved on (within 3 s before you
began), it goes back to the one whose over had ended, the station you are answering. After
your transmission it keeps the station if it answers, else takes whoever calls (as after a
CQ). Once you have sent, it waits 3 s instead of 1.2 s at the end of the station's over for
your reply. A very strong station pulling the AGC down can look like your transmission for a
moment; that only delays a move, the copy is the same. In the demo, which works its own
QSOs, none of this applies.

The demo's receiver is muted while it sends too, as on the IC-705 with semi break-in: from
the first element to 0.3 s after the last (the user's setting; `DISTILLCW_BREAK_IN` for
another). A caller who starts before the receiver is back loses his first characters, as he
would on the air: his first letter can then read as another (JJ5WB as OJ5WB) and the QSO be
logged with the wrong call, by the app or by ear. For pileups, keep the radio's break-in delay
short: callers start 0.4 s or more after we stop.

## 5. The screen

- **Waterfall** (top): the last 30 s of the band, with the band edges and a marker for each
  channel. Click a marker to show that channel; drag the bottom edge to resize.
- **Channel**: the selected channel's decoder input and all its text. When the picker has
  picked a station, its call is shown large above. × closes the channel.
- **Pick**: the picker's advice and this round's calls (next section).
- **Log** (bottom): one row per frequency. Each transmission is appended to the right, so a
  QSO reads from left to right. A new row starts after a 15 s gap; rows not heard for a
  minute are hidden (tick **Old** to show them). Calls are highlighted. **Characters the
  decoder was less than 60% sure of are faint with a dotted underline**; hover over them to
  see how sure it was.

### The picker (Pick panel)

The decoder is the learnt model; the picker is not. It is a set of rules written by hand
(below), applied to what the decoder copied: it learns nothing, and a better picker is a
change to these rules. The demo's virtual operator (section 6) uses the same rules.

A *round* is one group of callers: with a sound card or a WAV file it starts at the first
character after 1.6 s with nothing on the band. The panel lists the calls and fragments of
the round in the order they came in, with the time since the round began, the frequency,
the level and how sure the decoder was of the call's least certain character.

The advice at the top is one of:

| Advice | Meaning |
|---|---|
| a call, e.g. `JA1ABC` | Work this station |
| a fragment, e.g. `JA3?` | Nothing complete came through; send the fragment as a partial call |
| `AGN?` | The callers stopped and nothing could be read |

How it chooses:

- A call is answered only when every character is sure enough: 70% in Skimmer mode, 50% in
  Single mode. A call below that is shown in colour in the Pick panel. A wrong pick costs one
  correction (the station sends its call back), about as long as the AGN? it saves.
- Among the calls that qualify, the earliest **sure, clear and unambiguous** call wins: one
  copied at 97% or more, with no other signal within 60 Hz at the time, and no similar
  reading beside it (one to two characters off). Failing that, the earliest unambiguous call;
  failing that, the earliest call.
- A station 15 dB or more above the others is picked first.
- A station gains nothing by calling twice: being copied twice does not move it up.

The picker only advises. Whom you work is up to you.

## 6. The demo

The demo is a simulated DX pileup that the app works by itself, from nothing but what the
decoder copies. Your call is JL1NIE unless you set another in ⚙ (My call). Use it to see how the skimmer and the picker behave, or
to practise reading a pileup. What the operator does (whom to answer, when to send AGN? or a
partial call, where to call) follows rules written by hand, as the picker does; only the
copying is the learnt model.

Callers behave as in a real pileup, not as dice thrown each round: each has habits of its own
(how fast it answers a CQ, how keen it is to call again), and after AGN? or a partial call the
same stations call again at about the same moment, so a pileup does not spread out by itself.

- **Pileup**: 60 stations are waiting at the start, 6 more arrive each minute, and 1 to 10
  call at once (⚙ Stations at once); worked with the skimmer. Most callers are at your frequency (zero beat,
  ±30 Hz); the rest spread over ±650 Hz around 850 Hz.
- **Single**: a few callers (2 a minute) within ±250 Hz of 700 Hz, worked with the single
  decoder.
- On every demo's band the noise rises and falls, static crashes, and a caller flutters
  now and then (one in ten; in the contest, east-coast stations).
- **Contest**: you run in the ARRL International DX CW contest from Japan. Only W/VE
  stations call (4 a minute by default, ⚙ Contest arrivals; 1 to 5 at once, ⚙ Stations at once), at the speeds and strengths the Reverse Beacon
  Network shows for them in Japan, and send `5NN` and their state or province (the ARRL DX rules' list: 48 states, DC, the
  Canadian provinces and territories, and LB). The band has
  noise that rises and falls, static crashes and a fluttery signal now and then, and three
  other JA stations run 80-400 Hz from you, each now and then answered by a W/VE station (some
  of them stations that call you too, busy with that QSO meanwhile). Worked with the single
  decoder; the log shows each state, and a QSO with the wrong state is marked. You send `5NN
  ATT` (100 W; ⚙ My power), and `TU JL1NIE TEST` when you give your call. A state is taken when it fits
  the call's area or is heard twice; else the app asks `ST?` (three times at most).
  The single decoder leaves a station that sends CQ/TEST or a call that is no contact for you
  (a JA), and a skimmer over the whole passband runs beside it, as a runner listens to the band
  around him: where it hears another station's CQ and its JA call, it remembers that run
  frequency, and a W/VE call heard there is calling that station, not you. A caller only the
  skimmer copied is answered too, and the single decoder goes to him. 1% of the stations
  you work call again 1-10 minutes later (a dupe): worked as any QSO, as most runners do, and
  not counted.
- **Contest, S&P**: search and pounce instead of running, on 40 m. The band from 7.000 to
  7.045 MHz holds 60 W/VE runners (most below 7.030, the CW segment of the JA band plan; none
  closer than 300 Hz), each running all along with 1-5 JA stations (⚙ Stations at once) calling him on pitches of
  their own. Around the one you call, 1 or 2 more runners are put 100-250 Hz away (⚙ S&P: runners
  nearby), closer than on the band itself. You go from a spot to the nearest runner not yet worked (the call
  comes with the spot) and zero-beat him; the band moves with you, so his neighbours and their
  callers are other stations every time, and you land anywhere in his cycle of CQs and QSOs.
  After a QSO he always sends TU (`TU W1XX TEST`, `TU W1XX` or `TU`). You call him once his
  call is out or his TU has ended, whoever else is calling; he answers the call he copies clear first, and you call on his pitch unless a
  caller was heard there while he listened, then 40 Hz or more from the callers heard, within
  60 Hz of him (he listens through a 250-500 Hz filter; the waterfall and the TX line show how
  far from him, e.g. `◆ -40`). When fading
  cuts his call, the parts heard over several overs complete it; his state is learnt from his
  QSOs with the others too, so an answer whose state was lost is still logged. With **Peek**
  ticked the app calls as soon as the decoder's peek completes his CQ (about 0.2 s after he
  stops), otherwise once the final copy is out (0.5-1 s later): compare the two. The Operator
  panel shows the frequency you are on (`7.023.40`; it blinks as you move), the runner, the state (tuning,
  waiting for his CQ to end, called) and the QSOs an hour; [results.md](results.md) has the
  race measured against a modelled human.

The QSO goes CQ → a caller's call → `CALL 5NN` → its report (`5NN TU`, `R 5NN`, …) →
`TU` (your call every 3–5 QSOs). If you send a call 1–2 characters off, that station sends
its call back until you get it right, then answers `TU` alone; you close with `TU` and your call.

The Operator panel shows what you sent, the QSOs an hour so far, the log and who is really
on the air. In the Pick panel each copy is marked right (✓) or wrong (✗, with the true
call), and callers that were not copied are listed as missed. In ⚙ you can set the arrival
rate, how many stations call at once, your sending speed and the seed (the same seed gives the same pileup).

Callsigns come from JTDX's `ALLCALL7.TXT` if the app finds it (90% of them); set the
`JTDX_ALLCALL7` environment variable to its path if it is somewhere unusual. Otherwise the
calls are made up. The demo's operator never looks calls up in that list.

## 7. Settings (⚙)

Changes apply at the next Start.

| Setting | Default | What it does |
|---|---|---|
| Channel filter | ±50 Hz | Each channel's filter, either side of the station (±50 is 100 Hz in all). ±25 Hz rejects close neighbours better, but the S&P demo works far fewer stations with it; ±100 Hz tolerates drift |
| Reset after silence | on | A channel's decoder starts afresh after 4 s with no character, for models that can otherwise stop decoding after a long stretch of noise. The built-in model does not need it, so the app skips the reset whatever this says; it matters only with another model. Leave it on |
| Audio output | system default | Where WAV and demo audio is played |
| Radio filter | Off | Your radio's CW filter (its −6 dB width) and the pitch it is centred on. The skimmer and Single then look for signals only inside it: the Band is set a tenth of the width (at least 25 Hz) inside each edge, and Channels at most to as many channel filters as fit in that band (at most 12). For live audio and WAV files; the demo has its own receiver |
| Band | 300–1200 Hz | The pitch range the skimmer searches (up to 1550 Hz); set by Radio filter when that is on |
| Detection threshold | 6 dB | How far over the noise a signal must be to get a channel |
| Channels at most | 12 | The most channels open at once; set by Radio filter when that is on |
| Demo: arrivals, my call, our speed, seed | 6/min, JL1NIE, 30 wpm, 0 | See section 6 |
| Stations at once: Pileup, Single, Contest Run, Contest S&P | 1–10, 1–3, 1–5, 1–5 | The least and the most stations calling at the same time in each demo (30 at most). In the first three they call you: with a least of 0, as many as are waiting call, up to the most; with 1 or more, each round has a number between the two, and new stations come when too few are waiting. In S&P they are the other JA stations calling the runner besides you (0–0: you call alone) |
| My power | ATT | What you send for your power in the contest, after `5NN`. The other JA stations send theirs in many forms (`ATT`, `1TT`, `KW`, `5TT`, `2TT`, `5T`, …), each station always the same one, and one in ten sends `599` for `5NN` |
| S&P: runners nearby | 1–2 | In S&P, how many other stations (W/VE, some JA) run 100–250 Hz from the one you go to (4 at most), with callers of their own. The strongest W/VE one is called, and any of them may answer you |

## 8. Troubleshooting

| Symptom | What to check |
|---|---|
| Nothing on the waterfall | The input device; on macOS, microphone permission (section 1); the receiver's audio level |
| Signals on the waterfall but no channels | The pitch is inside the Band; lower the detection threshold |
| Text appears late | Normal: the decoder looks up to about 1 s ahead, and a word is shown when it ends |
| Characters missing at the start of a station | The channel opens when the signal is detected and catches up on the last 3 s; very short transmissions may still lose a character |
| A neighbour's characters mixed in | Use the 25 Hz channel filter, or Single mode with the waterfall pinned |
| Short words or letters out of nothing, with a narrow radio filter (500 Hz or less) | Set Radio filter to your filter. With a Band wider than the filter, the detector takes the silence outside the filter for the noise floor and opens channels on the noise inside it |
| High CPU use | Set Radio filter, or lower Channels at most; each channel needs about 1.6 ms of CPU per second of audio |

## 9. Limits

- CW only. The model knows the letters, digits, `, . / ?` and the space; prosigns are shown
  as their letters (`BK`, `KN`, `AR`, `SK`).
- Pitches above 1550 Hz cannot be decoded (the model works at 3200 Hz).
- Two stations at the same pitch (within about 10 Hz) and the same strength cannot be told
  apart, as by ear.
- The app does not transmit and does not control the radio.

## 10. Build from source

```bash
cd apps/distillcw
cargo run --release -p distillcw-cli -- recording.wav       # command line: decode a WAV per station
cargo run --release -p distillcw-cli -- --iq band.cf32      # every station of a recorded IQ stream (40 m: 114 kS/s at 7.030 MHz)
cargo run --release -p distillcw-skim -- --spyserver HOST:PORT   # contest skimmer: the whole 40 m band from a SpyServer, spots on telnet port 7300
cd gui && npm install && npx tauri build                    # the app (Windows: NSIS installer, macOS: dmg)
npx tauri build --no-bundle                                 # Linux: just the program, target/release/distillcw
```

You need Rust and Node.js; on Linux also the WebKitGTK and ALSA development packages that
Tauri asks for. The model (H0b, `models/s3/h0/h0.dcwt`) is built into every binary and run in
int8 by distillcw-tiny, in pure Rust: there is no ONNX Runtime to link. `cargo run -p
distillcw-cli --features ort -- --model x_stream.onnx` runs an ONNX model (DeepCW's own, other
students).

The web version (needs `wasm-pack` and the `wasm32-unknown-unknown` Rust target):

```bash
cd apps/distillcw/gui && npm install
npm run build:web             # WASM engine (../web) + page, into dist-web/
npx vite preview --mode web   # serve it at http://localhost:4173/
```

It runs the model with `distillcw-tiny` (pure Rust, int8, as the app does) from the same
`.dcwt` (`models/s3/h0/h0.dcwt`). Pushes to `main` publish it on GitHub Pages
(`.github/workflows/distillcw-pages.yml`).

## 11. The contest skimmer (command line)

`distillcw-skim` decodes a whole CW band at once from a SpyServer (Airspy HF+, Airspy, RTL-SDR
with its HF option): every station of 7.000-7.060 MHz, each on its own channel, with the same
model as the app. It writes a spot for each station it identifies, to the screen and, in the DX
cluster's format, to every logger connected over telnet (N1MM+, zLog, CTESTWIN and others read
that):

```
DX de JL1NIE-#:   7012.3  JA1ABC       CW  25 dB  CQ                 1234Z
```

Download `distillcw-skim-<version>-windows-x64.zip` or `-macos-aarch64.tar.gz` from the release
page and unpack it (on macOS run `xattr -d com.apple.quarantine distillcw-skim
distillcw-fake-spyserver` once; on Windows keep `distillcw-skim-v3.exe` beside
`distillcw-skim.exe`: on a CPU with AVX2 and FMA it takes over, 10% faster). Then, in a terminal:

```
distillcw-skim --spyserver HOST:PORT --call YOURCALL
```

and point the logger's telnet cluster at the PC, port 7300. The options:

| Option | Default | |
|---|---|---|
| `--spyserver HOST:PORT` | | the SpyServer; it reconnects by itself |
| `--span LO HI` | `7000 7060` | the band, kHz; the lowest rate reaching it is asked for (114 kS/s on an HF+) |
| `--centre KHZ` | the middle of the span | where the receiver is tuned |
| `--gain N` | as it is | the device's gain index, if the server lets this client set it |
| `--call CALL` | `JL1NIE` | your call, in the spots as `CALL-#` |
| `--port N` | `7300` | the telnet port; `0` for none |
| `--threads N` | half the logical CPUs | never more than all but one: a logger on the same PC stalls when every core is busy |
| `--float` | | the model in float32 (int8 by default: twice as fast, the same copy) |
| `--iq FILE --iq-fs HZ --iq-centre KHZ` | | a recording (raw complex float32) instead of a server; `--realtime` plays it at its own pace |

A call is spotted once it has been copied the same twice on a channel within 2 minutes (a bust
seldom comes out the same twice), marked `CQ` when `CQ` or `TEST` was sent with it, and not again
within 500 Hz for 10 minutes. The SNR is in 2500 Hz, taken while the station sent its call.
A caller sending his call only once is not spotted. Every 10 s it shows how fast it runs against
real time; under 1.0x it cannot keep up (a busy contest band, 175-185 channels, needs about one
core of an Apple M-series).

**Try it without a radio**: `distillcw-fake-spyserver` is a stand-in SpyServer with a synthetic
ALL JA contest on 40 m (80 stations calling CQ and their callers, as many, as strong and as fast
as the Reverse Beacon Network saw in 2026):

```
distillcw-fake-spyserver                      # serves 127.0.0.1:5555
distillcw-skim --spyserver 127.0.0.1:5555     # in another terminal
telnet 127.0.0.1 7300                         # and a third, or your logger
```

`--seed N` gives another band, `--runners N` more or fewer stations, `--truth FILE` writes the
stations on the band (to check the spots against).
