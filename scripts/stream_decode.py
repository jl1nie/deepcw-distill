"""Reference streaming decoder for a *_stream.onnx model (numpy + onnxruntime only).

    python scripts/stream_decode.py export/st96_stream.onnx --wav test.wav
    python scripts/stream_decode.py export/st96_stream.onnx --synthetic 40 --snr -10   # CER check
    python scripts/stream_decode.py export/st96_stream.onnx --w1aw data/w1aw/eval.npz --snr -10 --clips 200

Audio is turned into spectrogram frames as it arrives (hop 48 at 3200 Hz, each
frame needs 128 samples = 40 ms of look-ahead). The noise level is estimated
from a rolling buffer of past frames instead of the whole clip. Every 2*chunk
frames one model step runs and the CTC output is collapsed incrementally.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

FS, FFT, HOP = 3200, 256, 48
BIN0, BIN1 = 32, 97
RAYLEIGH = math.sqrt(-2.0 * math.log(0.1))
CENTRE = slice(30, 35)     # spectrogram bins of a channel's centre, 775-825 Hz
ONSET_REPLAY = 2           # chunks run again at an onset reset: the pre-roll and its own


class Onset:
    """A transmission starts when the energy at the channel's centre stays `ratio` times above
    its floor (the 0.2 quantile of the last `floor_s`) for `min_rows` spectrogram rows (15 ms)
    after at least `quiet_s` without such energy. As distillcw-tiny's decoder::Onset."""

    def __init__(self, ratio: float = 8.0, min_rows: int = 3, quiet_s: float = 1.5, floor_s: float = 4.0):
        self.ratio, self.min_rows, self.quiet_s, self.floor_s = ratio, min_rows, quiet_s, floor_s


def needs_idle_reset(meta: dict) -> bool:
    """Whether a streaming model needs the idle reset: only when its stacked context (every
    layer's cached keys, own chunk and depthwise-conv history) outlives the 12 s training clips.
    The same rule as distillcw-core's `Meta::needs_idle_reset` and distillcw-tiny's
    `Config::idle_reset_s`."""
    frames = sum(meta["state_shapes"][n][2] + meta["left_context_frames"] + meta["chunk_encoder_frames"]
                 for n in meta["state_names"] if n.startswith("cv"))
    return frames * 0.03 > 12.0


class StreamingDecoder:
    def __init__(self, model_path: str, noise_window_s: float = 6.0, threads: int = 1,
                 reset_after_s: float | None = 4.0, replay_chunks: int = 2, onset: Onset | None = None):
        meta = json.load(open(model_path + ".json"))
        self.meta = meta
        self.chars = meta["chars"]
        self.blank = meta["blank_index"]
        self.in_frames = meta["chunk_input_frames"]
        self.names = meta["state_names"]
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        self.state = [np.zeros(meta["state_shapes"][n], np.float32) for n in self.names]
        self.window = np.hanning(FFT + 1)[:-1].astype(np.float32)
        # stream buffer; frame i covers stream samples [i*HOP - FFT/2, i*HOP + FFT/2)
        self.buf = np.zeros(FFT // 2, np.float32)  # zeros before the start
        self.off = -FFT // 2                       # stream index of buf[0]
        self.next_frame = 0
        self.raw: list[np.ndarray] = []  # pending raw magnitude frames
        self.hist = np.zeros((0, BIN1 - BIN0), np.float32)
        self.hist_len = int(noise_window_s * FS / HOP)
        self.prev = -1
        self.text = ""
        self.frames_out = 0
        self.la = self.meta.get("lookahead_chunks", 0)
        self.skip = self.la
        self.step_seconds = 0.0
        # Reset: after `reset_after_s` of decoded audio with no character, zero the model state
        # and replay the last `replay_chunks` chunks into it. A long stretch of noise drives the
        # causal model into a state it never met in training (it then misses even strong
        # signals); this keeps the state within "a few seconds since the last decode or start".
        # The replay recovers a character whose keying began just before the reset.
        self.reset_after = reset_after_s
        self.replay_chunks = replay_chunks
        self.recent: list[np.ndarray] = []   # raw frames of the last chunks, for the replay
        self.idle_frames = 0                 # output frames since the last character
        self.resets = 0
        self.on_spec = None                  # optional callback(spec [frames, bins]) for displays
        self._replaying = False
        # Onset reset (off unless `onset` is given): also start afresh when a transmission
        # starts in the channel, running the chunk before it and its own again, so each
        # transmission starts from noise as in training.
        self.onset = onset
        self.centre: list[float] = []
        self.rows_quiet = self.run_rows = self.quiet_before_run = 0
        self.onsets = 0
        self.hold_noise = False

    def _noise(self) -> float:
        flat = np.sort(self.hist.reshape(-1))
        q = float(flat[math.floor(0.9 * (len(flat) - 1))]) / RAYLEIGH
        return max(q, float(flat[-1]) * 1e-3, 1e-5)

    def push(self, samples: np.ndarray) -> str:
        """Feed audio (float32, 3200 Hz). Returns newly decoded text."""
        self.buf = np.concatenate([self.buf, samples.astype(np.float32)])
        out = ""
        while self.next_frame * HOP + FFT // 2 <= self.off + len(self.buf):
            st = self.next_frame * HOP - FFT // 2 - self.off
            frame = self.buf[st: st + FFT] * self.window
            self.raw.append(np.abs(np.fft.rfft(frame))[BIN0:BIN1].astype(np.float32))
            self.next_frame += 1
            if len(self.raw) == self.in_frames:
                out += self._step()
        drop = self.next_frame * HOP - FFT // 2 - self.off
        if drop > 0:
            self.buf = self.buf[drop:]
            self.off += drop
        return out

    def _step(self) -> str:
        raw = np.stack(self.raw)
        self.raw = []
        if not self.hold_noise:     # our transmitter on: the muted receiver's silence stays out
            self.hist = np.concatenate([self.hist, raw])[-self.hist_len:]
        onset = self._detect(raw)
        self.recent = (self.recent + [raw])[-max(self.replay_chunks, ONSET_REPLAY):]
        if onset:
            return self._onset_reset()
        out = self._run(raw)
        if self.reset_after is not None and self.idle_frames * 0.03 > self.reset_after:
            self.reset()
        return out

    def _detect(self, raw: np.ndarray) -> bool:
        o = self.onset
        if o is None:
            return False
        rows_s = FS / HOP
        floor = max(float(np.quantile(self.centre, 0.2, method="lower")), 1e-20) if len(self.centre) >= rows_s else None
        hit = False
        for e in (raw[:, CENTRE] ** 2).sum(1):
            if floor is not None and e > o.ratio * floor:
                if self.run_rows == 0:
                    self.quiet_before_run = self.rows_quiet
                self.run_rows += 1
                if self.run_rows >= o.min_rows:
                    # a run shorter than min_rows (a noise spike) still counts as quiet
                    self.rows_quiet = 0
                    if self.run_rows == o.min_rows and self.quiet_before_run >= int(o.quiet_s * rows_s):
                        hit = True
                else:
                    self.rows_quiet += 1
            else:
                self.run_rows = 0
                self.rows_quiet += 1
            self.centre.append(float(e))
        self.centre = self.centre[-int(o.floor_s * rows_s):]
        return hit

    def _onset_reset(self) -> str:
        """Fresh state at the start of a transmission: run the chunk before it and its own chunk
        (not yet run) again; their output follows what was already emitted."""
        self.onsets += 1
        self.state = [np.zeros_like(x) for x in self.state]
        self.skip = self.la
        self.prev = -1
        self.idle_frames = 0
        n = min(len(self.recent), ONSET_REPLAY)
        self.frames_out -= (n - 1 - self.la) * self.meta["chunk_encoder_frames"]
        return "".join(self._run(raw) for raw in self.recent[-n:])

    def _run(self, raw: np.ndarray) -> str:
        spec = np.log1p(raw / self._noise()).astype(np.float32)[None, None]
        if self.on_spec is not None and not self._replaying:
            self.on_spec(spec[0, 0])
        feed = {"spectrogram": spec}
        feed.update({f"in_{n}": v for n, v in zip(self.names, self.state)})
        t0 = time.perf_counter()
        res = self.sess.run(None, feed)
        self.step_seconds += time.perf_counter() - t0
        lp, self.state = res[0][0], res[1:]
        if self.skip > 0:            # look-ahead model: the first outputs belong to no chunk yet
            self.skip -= 1
            return ""
        s = self._emit(lp)
        self.idle_frames = 0 if s.strip() else self.idle_frames + len(lp)
        return s

    def _emit(self, lp: np.ndarray) -> str:
        """Greedy CTC collapse of one step's output frames; advances frames_out."""
        out = []
        for i in lp.argmax(-1):
            i = int(i)
            if i != self.prev and i != self.blank:
                out.append(self.chars[i])
            self.prev = i
        self.frames_out += len(lp)
        s = "".join(out)
        self.text += s
        return s

    def reset(self) -> None:
        """Fresh model state, then replay the recent chunks (their output frames are rewound so
        frames_out stays aligned with the audio). The noise estimate is kept."""
        self.resets += 1
        self.state = [np.zeros_like(x) for x in self.state]
        self.skip = self.la
        self.prev = -1
        self.idle_frames = 0
        c_out = self.meta["chunk_encoder_frames"]
        recent = self.recent[-self.replay_chunks:]
        self.frames_out -= (len(recent) - self.la) * c_out
        self._replaying = True
        for raw in recent:
            self._run(raw)
        self._replaying = False

    def restart(self, lead_chunks: int = 1) -> None:
        """Fresh model state: our own transmission just ended (whoever answers is a new station).
        The new state first runs `lead_chunks` chunks of silence, the muted receiver as it was,
        so it starts from a quiet input as in training: a caller who began during our break-in
        delay is heard from the middle of a character, and a state started there stays dead.
        The noise estimate is kept."""
        self.state = [np.zeros_like(x) for x in self.state]
        self.skip = self.la
        self.prev = -1
        self.idle_frames = 0
        self.recent = []
        self.centre = []
        self.rows_quiet = self.run_rows = self.quiet_before_run = 0
        quiet = np.zeros((self.in_frames, BIN1 - BIN0), np.float32)
        self.frames_out -= (lead_chunks - self.la) * self.meta["chunk_encoder_frames"]
        self._replaying = True
        for _ in range(lead_chunks):
            self._run(quiet)
        self._replaying = False

    def flush(self) -> str:
        pad = np.zeros(int(1.5 * FS), np.float32)  # push silence so the last chunk runs
        return self.push(pad)

    def result(self) -> str:
        return " ".join(self.text.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--wav")
    ap.add_argument("--synthetic", type=int, help="decode N synthetic clips and report CER")
    ap.add_argument("--w1aw", help="decode clips of this W1AW eval set (.npz) and report CER")
    ap.add_argument("--clips", type=int, help="with --w1aw: number of clips (default all)")
    ap.add_argument("--snr", type=float, default=-10.0, help="99 = clean (W1AW only)")
    ap.add_argument("--noise-window", type=float, default=6.0)
    ap.add_argument("--reset-after", type=float, default=None,
                    help="reset the model state after this many seconds with no character (0: never; "
                         "default: 4 for a model that needs it, see needs_idle_reset, else never)")
    a = ap.parse_args()
    if a.reset_after is None:
        a.reset_after = 4.0 if needs_idle_reset(json.load(open(a.model + ".json"))) else 0.0

    if a.wav:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from deepcw_distill.data import read_wav
        x = read_wav(Path(a.wav))
        d = StreamingDecoder(a.model, a.noise_window, reset_after_s=a.reset_after or None)
        blk = int(0.1 * FS)
        for i in range(0, len(x), blk):
            s = d.push(x[i: i + blk])
            if s:
                print(f"[{(i + blk) / FS:7.2f}s] {s}", flush=True)
        d.flush()
        print("\n" + d.result())
        print(f"model time {1000 * d.step_seconds / max(d.frames_out * 0.03, 1e-9):.1f} ms per second of audio")
    if a.synthetic or a.w1aw:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from deepcw_distill.decode import cer
        if a.w1aw:
            from deepcw_distill.w1aw import load_eval
            audio, refs = load_eval(a.w1aw, [a.snr], max_clips=a.clips)[a.snr]
        else:
            from deepcw_distill.data import fixed_eval_set
            audio, refs = fixed_eval_set(a.synthetic, [a.snr])[a.snr]
        hyps = []
        for x in audio:
            d = StreamingDecoder(a.model, a.noise_window, reset_after_s=a.reset_after or None)
            d.push(x); d.flush()
            hyps.append(d.result())
        print(f"streaming CER at {a.snr:g} dB: {cer(hyps, refs):.2f}% ({len(refs)} {'W1AW' if a.w1aw else 'synthetic'} clips)")


if __name__ == "__main__":
    main()
