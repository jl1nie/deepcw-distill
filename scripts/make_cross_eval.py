"""Put the pileup benchmark and the Wi-Fi evaluation through each other's decoding path.

The pileup benchmark (scripts/eval_pileup.py) decodes every 11.5 s clip with a new decoder,
and every clip starts with noise before the wanted station. The Wi-Fi evaluation
(scripts/make_wifi_eval.py) decodes one long stream, as the app and the CoreS3 do. This
writes two folders in the Wi-Fi evaluation's format (stream.wav, 8 kHz, and manifest.json),
so scripts/decode_wifi_eval.py (with or without --fresh), decode_stream and
scripts/score_wifi_eval.py run on both:

  pileup: the benchmark's clips (fixed_pileup_set) back to back, one scene each, one gain
  overs:  every wanted transmission of a Wi-Fi evaluation folder, cut from 1 s before it
          to 0.5 s after, one scene each (--fresh then decodes each one as the benchmark does)

  python scripts/make_cross_eval.py pileup data/xpile --clips 24
  python scripts/make_cross_eval.py overs data/xovers --src data/wifi_eval

Each scene carries "set" (the pileup set, or the Wi-Fi scene it came from) for grouping."""
from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    n_out = int(round(len(x) * fs_out / fs_in))
    X = np.fft.rfft(x)
    Y = np.zeros(n_out // 2 + 1, complex)
    k = min(len(X), len(Y))
    Y[:k] = X[:k]
    return np.fft.irfft(Y, n_out) * (n_out / len(x))


def write(folder: Path, pcm: np.ndarray, man: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with wave.open(str(folder / "stream.wav"), "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())
    (folder / "manifest.json").write_text(json.dumps(man))
    print(f"{folder}: {len(man['scenes'])} scenes, {man['dur_s'] / 60:.1f} min")


def pileup(out: Path, n: int, seed: int, gain: float) -> None:
    from deepcw_distill.pileup import fixed_pileup_set
    from deepcw_distill.synth import FS
    pcm, scenes, off = [], [], 0.0
    for name, (mix, _, _, clips) in fixed_pileup_set(n, seed=seed).items():
        for i, (x, c) in enumerate(zip(mix, clips)):
            # one gain for every clip: the noise (sigma 1 before the clip's AGC) stays at one level
            y = resample(x.astype(np.float64), FS, 8000) * gain
            txs = [dict(station=0, target=True, f0=float(s.f0), t0=float(s.start), t1=len(x) / FS, text=s.text)
                   for s in c.stations if s.target]
            scenes.append(dict(name=f"{name}_{i:02d}", set=name, cond={}, txs=txs, offset_s=off, dur_s=len(y) / 8000))
            pcm.append(y)
            off += len(y) / 8000
    write(out, np.concatenate(pcm), dict(fs=8000, pitch=700.0, seed=seed, dur_s=off, scenes=scenes))


def overs(src: Path, out: Path) -> None:
    man = json.loads((src / "manifest.json").read_text())
    with wave.open(str(src / "stream.wav")) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float64) / 32768
    pcm, scenes, off = [], [], 0.0
    for sc in man["scenes"]:
        for k, t in enumerate(t for t in sc["txs"] if t["target"]):
            a, b = max(0.0, t["t0"] - 1.0), min(sc["dur_s"], t["t1"] + 0.5)
            y = x[round((sc["offset_s"] + a) * 8000):round((sc["offset_s"] + b) * 8000)]
            scenes.append(dict(name=f"{sc['name']}#{k}", set=sc["name"], cond=sc["cond"],
                               txs=[dict(t, t0=t["t0"] - a, t1=t["t1"] - a)], offset_s=off, dur_s=len(y) / 8000))
            pcm.append(y)
            off += len(y) / 8000
    write(out, np.concatenate(pcm), dict(fs=8000, pitch=man["pitch"], seed=man["seed"], dur_s=off, scenes=scenes))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["pileup", "overs"])
    ap.add_argument("out")
    ap.add_argument("--src", help="overs: the Wi-Fi evaluation folder to cut")
    ap.add_argument("--clips", type=int, default=24, help="pileup: clips per set (11 sets)")
    ap.add_argument("--seed", type=int, default=98765, help="pileup: as scripts/eval_pileup.py")
    ap.add_argument("--gain", type=float, default=0.5)
    a = ap.parse_args()
    if a.kind == "pileup":
        pileup(Path(a.out), a.clips, a.seed, a.gain)
    else:
        if not a.src:
            ap.error("overs needs --src")
        overs(Path(a.src), Path(a.out))


if __name__ == "__main__":
    main()
