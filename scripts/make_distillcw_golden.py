"""Reference data for apps/distillcw (the Rust skimmer), from the Python implementation.

    python scripts/make_distillcw_golden.py            # writes apps/distillcw/core/tests/data/

Raw little-endian float32 files plus golden.json:
  resample_in.f32   0.3 s of a 700 Hz + 2500 Hz mix at 48 kHz
  resample_out.f32  deepcw_gui.audio.Resampler output (3200 Hz), fed in fixed odd-sized blocks
  chan_in.f32       12 s of simulated pileup audio at 3200 Hz
  steer_out.f32     qsosim.Steer(639 Hz, bw 25, out 800 Hz) of it, fed in 320-sample blocks
  spec.f32          the decoder input frames [n, 65] (log1p(power / noise))
  logp.f32          the model output per step [m, 42] (after the look-ahead skip)
golden.json: block sizes, shapes, the decoded text, resets, and the engine's lines on chan_in.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import deepcw_distill.qsosim as q  # noqa: E402
from deepcw_gui.audio import Resampler  # noqa: E402
from deepcw_gui.engine import Engine  # noqa: E402
from stream_decode import StreamingDecoder  # noqa: E402

OUT = ROOT / "apps/distillcw/core/tests/data"
MODEL = ROOT / "apps/distillcw/models/model_stream.onnx"
BLOCKS = [1, 7, 480, 1023, 4800, 333]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold = {"blocks": BLOCKS}

    fs = 48000
    t = np.arange(int(0.3 * fs)) / fs
    x = (np.sin(2 * np.pi * 700 * t) + 0.5 * np.sin(2 * np.pi * 2500 * t)).astype(np.float32)
    rs, out, i, k = Resampler(fs), [], 0, 0
    while i < len(x):
        n = BLOCKS[k % len(BLOCKS)]
        out.append(rs(x[i:i + n])); i += n; k += 1
    x.tofile(OUT / "resample_in.f32")
    np.concatenate(out).astype(np.float32).tofile(OUT / "resample_out.f32")
    # 8 kHz (the IC-705's network audio): a tone at 700 Hz and a strong one at 900 Hz, whose
    # image at 700 Hz the linear interpolation used to leave
    fs8 = 8000
    t8 = np.arange(int(0.5 * fs8)) / fs8
    x8 = (0.1 * np.sin(2 * np.pi * 700 * t8) + 0.8 * np.sin(2 * np.pi * 900 * t8)).astype(np.float32)
    rs, out, i, k = Resampler(fs8), [], 0, 0
    while i < len(x8):
        n = BLOCKS[k % len(BLOCKS)]
        out.append(rs(x8[i:i + n])); i += n; k += 1
    x8.tofile(OUT / "resample8_in.f32")
    np.concatenate(out).astype(np.float32).tofile(OUT / "resample8_out.f32")

    # pileup audio from the QSO simulator (oracle decoder: no model involved)
    cap = {}

    class W(q.World):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            cap["w"] = self
    q.World = W
    q.run("oracle", 0.5, 6.0, 0, None, "XX9DX", 0.9, 10, 50.0, False, rate_end=3.0)
    rx = cap["w"].rx[: 12 * 3200].astype(np.float32)
    rx.tofile(OUT / "chan_in.f32")

    st = q.Steer(639.0, bw=25.0, out_pitch=800.0)
    d = StreamingDecoder(str(MODEL), reset_after_s=4.0)
    specs, logps = [], []
    d.on_spec = lambda s: specs.append(s.copy())
    emit = d._emit

    def rec(lp):
        logps.append(lp.copy())
        return emit(lp)
    d._emit = rec
    ys = []
    for j in range(0, len(rx), 320):
        y, _ = st.process(rx[j:j + 320])
        ys.append(y)
        d.push(y)
    np.concatenate(ys).astype(np.float32).tofile(OUT / "steer_out.f32")
    np.concatenate(specs).astype(np.float32).tofile(OUT / "spec.f32")
    np.concatenate(logps).astype(np.float32).tofile(OUT / "logp.f32")
    gold["spec_frames"] = int(sum(len(s) for s in specs))
    gold["logp_frames"] = int(sum(len(s) for s in logps))
    gold["text"] = d.text
    gold["resets"] = d.resets
    gold["frames_out"] = d.frames_out

    e = Engine(str(MODEL))
    for j in range(0, len(rx), 1600):
        e.push(rx[j:j + 1600])
    gold["engine"] = sorted([[round(c.f, 1), Engine.text(c)] for c in e.channels], key=lambda r: r[0])
    json.dump(gold, open(OUT / "golden.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in gold.items() if k != "engine"}))
    for f, txt in gold["engine"]:
        print(f"  {f:7.1f} {txt!r}")


if __name__ == "__main__":
    main()
