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


class StreamingDecoder:
    def __init__(self, model_path: str, noise_window_s: float = 6.0, threads: int = 1):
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
        self.skip = self.meta.get("lookahead_chunks", 0)
        self.step_seconds = 0.0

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
        self.hist = np.concatenate([self.hist, raw])[-self.hist_len:]
        spec = np.log1p(raw / self._noise()).astype(np.float32)[None, None]
        feed = {"spectrogram": spec}
        feed.update({f"in_{n}": v for n, v in zip(self.names, self.state)})
        t0 = time.perf_counter()
        res = self.sess.run(None, feed)
        self.step_seconds += time.perf_counter() - t0
        lp, self.state = res[0][0], res[1:]
        if self.skip > 0:            # look-ahead model: the first outputs belong to no chunk yet
            self.skip -= 1
            return ""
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
    a = ap.parse_args()

    if a.wav:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from deepcw_distill.data import read_wav
        x = read_wav(Path(a.wav))
        d = StreamingDecoder(a.model, a.noise_window)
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
            d = StreamingDecoder(a.model, a.noise_window)
            d.push(x); d.flush()
            hyps.append(d.result())
        print(f"streaming CER at {a.snr:g} dB: {cer(hyps, refs):.2f}% ({len(refs)} {'W1AW' if a.w1aw else 'synthetic'} clips)")


if __name__ == "__main__":
    main()
