"""Decode the Wi-Fi evaluation stream (scripts/make_wifi_eval.py) on the host with the float
ONNX model, as the reference the CoreS3 is compared with: the desktop engine's single mode,
one 50 Hz channel tuned to the wanted station's true frequency in each scene (perfect tuning:
no lock, no AFC error, no int8, no real-time limit; --at-pitch holds it at the receiver's
pitch instead; --fresh starts a new decoder in every scene). In a scene where the wanted
station changes (the "running CQ" scenes, make_wifi_eval.py --cq) the channel moves to each
one half a second before it starts. --txrx uses the scenes' own transmissions (`tx` in the
manifest, as the radio reports them over CI-V): the decoder starts afresh when each ends. Writes
`[text] "..."` lines, one per decoded transmission, for scripts/score_wifi_eval.py.

  python scripts/decode_wifi_eval.py data/wifi_eval --out host_float.log
  python scripts/decode_wifi_eval.py data/wifi_eval --model apps/distillcw/models/st96la_c_stream.onnx --out st96.log

Needs numpy and onnxruntime only."""
from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from deepcw_gui.audio import Resampler  # noqa: E402
from deepcw_gui.engine import Engine  # noqa: E402
from stream_decode import Onset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="the folder with stream.wav and manifest.json")
    ap.add_argument("--model", default=str(ROOT / "apps/distillcw/models/model_stream.onnx"),
                    help="streaming ONNX (default: the app's st120la)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--at-pitch", action="store_true", help="hold the channel at the pitch, not on each station")
    ap.add_argument("--bw", type=float, default=50.0, help="the channel's width (Hz, 50)")
    ap.add_argument("--reset-after", type=float, default=4.0,
                    help="the decoder's idle reset, s (0: never; the app and the device use 4)")
    ap.add_argument("--replay", type=int, default=2, help="chunks run again after an idle reset (2)")
    ap.add_argument("--onset", action="store_true", help="also reset at the start of each transmission")
    ap.add_argument("--onset-ratio", type=float, default=8.0, help="the onset detector's threshold over its floor")
    ap.add_argument("--txrx", action="store_true",
                    help="start the decoder afresh when each of our own transmissions ends (CQ scenes)")
    ap.add_argument("--txrx-noise-in", action="store_true",
                    help="with --txrx: let the muted receiver's silence into the noise estimate "
                         "(the device keeps it out)")
    ap.add_argument("--fresh", action="store_true",
                    help="a new decoder for every scene (state carried from earlier transmissions left out)")
    a = ap.parse_args()
    d = Path(a.folder)
    man = json.loads((d / "manifest.json").read_text())
    with wave.open(str(d / "stream.wav")) as w:
        fs = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
    y = Resampler(fs)(x)
    lines: list[tuple[float, str]] = []
    cpu = 0.0
    e = ch = None
    step = 3200
    for sc in man["scenes"]:
        if e is None or a.fresh:
            if e is not None:
                e.push(np.zeros(5 * 3200, np.float32))
                e.flush()
                lines += [(t + t_base, s) for t, s in ch.lines]
                cpu += e.cpu_s
            e = Engine(a.model, bw=a.bw, reset_after=a.reset_after or None,
                       decoder_kw=dict(replay_chunks=a.replay, onset=Onset(a.onset_ratio) if a.onset else None))
            ch = e.set_single(float(man["pitch"]))
            t_base = sc["offset_s"]
        tg = [t for t in sc["txs"] if t["target"]]
        f0 = tg[0]["f0"] if tg else man["pitch"]
        if not a.at_pitch:
            ch.st.f = float(f0)            # Steer retunes phase-continuously
        i0, i1 = round(sc["offset_s"] * 3200), round((sc["offset_s"] + sc["dur_s"]) * 3200)
        moves = sorted((t["t0"] - 0.5, float(t["f0"])) for t in tg)
        ours = sc.get("tx", [])
        if len({t["f0"] for t in tg}) <= 1 and not (a.txrx and ours):
            for k in range(i0, min(i1, len(y)), step):
                e.push(y[k:min(k + step, i1)])
            continue
        was_tx = False
        for k in range(i0, min(i1, len(y)), 320):
            ts = (k - i0) / 3200
            while moves and moves[0][0] <= ts:
                if not a.at_pitch:
                    ch.st.f = moves[0][1]
                moves.pop(0)
            if a.txrx:
                tx = any(t0 <= ts < t1 for t0, t1 in ours)
                ch.dec.hold_noise = tx and not a.txrx_noise_in
                if tx:
                    was_tx = True
                elif was_tx:
                    ch.dec.restart()
                    was_tx = False
            e.push(y[k:min(k + 320, i1)])
    e.push(np.zeros(5 * 3200, np.float32))
    e.flush()
    lines += [(t + t_base, s) for t, s in ch.lines]
    cpu += e.cpu_s
    with open(a.out, "w") as f:
        for t, s in lines:
            s = " ".join(s.split())
            if s:
                f.write(f"{t:9.2f} [text] {json.dumps(s + ' ')}\n")
    print(f"{a.out}: {len(lines)} lines, {len(y) / 3200 / 60:.1f} min of audio in {cpu:.0f} s")


if __name__ == "__main__":
    main()
