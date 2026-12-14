"""Build the Wi-Fi evaluation stream for the CoreS3: receiver audio at 8 kHz from
deepcw_distill.rigsim (rig CW filter, AGC, fading, hand and bug keying, noise level changes,
QRM, transmissions joined midway), all scenes in one stream.wav with a manifest.json that
holds each transmission's text and time. docs/ja/wifi_eval.md has the whole procedure.

  python scripts/make_wifi_eval.py --out data/wifi_eval            # the sweep: 25 scenes of 90 s
  python scripts/make_wifi_eval.py --out data/wifi_mix --sweep 0 --random 20 --dur 180

The stream goes to the CoreS3 through `embedded/icom/examples/fake_radio.rs` (a stand-in for
the IC-705 on the LAN), and on the host through `embedded/tiny/examples/decode_stream.rs`;
`scripts/score_wifi_eval.py` scores either against the manifest."""
from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepcw_distill import rigsim  # noqa: E402


def write_wav(path: Path, x: np.ndarray) -> None:
    pcm = np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rigsim.FS)
        w.writeframes(pcm.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="folder for stream.wav and manifest.json")
    ap.add_argument("--sweep", type=int, default=1, help="1: one scene per factor value (25 scenes)")
    ap.add_argument("--random", type=int, default=0, help="scenes with every factor drawn at random")
    ap.add_argument("--dur", type=float, default=90.0, help="length of each scene, s")
    ap.add_argument("--pitch", type=float, default=700.0,
                    help="the receiver's CW pitch, Hz; the fake radio reports it over CI-V")
    ap.add_argument("--seed", type=int, default=705)
    ap.add_argument("--per-scene", action="store_true", help="also write each scene as its own .wav")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = np.random.default_rng(a.seed)
    plan = rigsim.sweep_conditions() if a.sweep else []
    plan += [(f"random{i:02d}", rigsim.random_conditions(r)) for i in range(a.random)]
    parts, scenes, t = [], [], 0.0
    for i, (name, cond) in enumerate(plan):
        sc = rigsim.make_scene(np.random.default_rng([a.seed, i]), cond, a.dur, a.pitch)
        parts.append(sc.audio)
        m = sc.manifest()
        m.update(name=name, offset_s=round(t, 3), dur_s=a.dur)
        scenes.append(m)
        if a.per_scene:
            write_wav(out / f"{i:02d}_{name.replace('=', '_')}.wav", sc.audio)
        n_t = sum(1 for x in sc.txs if x.target)
        print(f"{i:2d} {name:20s} {n_t} transmissions, {sum(len(x.text) for x in sc.txs if x.target)} chars"
              f"{', clipped %.2f%%' % (100 * sc.clipped) if sc.clipped else ''}")
        t += a.dur
    write_wav(out / "stream.wav", np.concatenate(parts))
    (out / "manifest.json").write_text(json.dumps(
        {"fs": rigsim.FS, "pitch": a.pitch, "seed": a.seed, "dur_s": round(t, 3), "scenes": scenes}, indent=1))
    print(f"{out / 'stream.wav'}: {len(scenes)} scenes, {t / 60:.1f} min")


if __name__ == "__main__":
    main()
