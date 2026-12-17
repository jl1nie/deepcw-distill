"""How fast a streaming model reads right again after a disturbance in mid-transmission
(viewpoint 5 of docs/en/model_family_plan.md).

    python scripts/recovery.py old=export/st120la_stream.onnx:reset new=models/s3/h0/h0_stream.onnx [--n 40]

Each scene: one station (a keyer, 18-30 WPM, 0 to +15 dB, at 800 Hz, where the channel view
puts it) sends about 30 s of words after 2 s of noise; one disturbance starts 6-14 s into the
transmission:
  qrn      a burst of static crashes, 0.5-2 s, 10-30 times the noise
  carrier  an unkeyed carrier within 20 Hz of the station, 1-5 s, 1-3 times its level
  fade     the station 30 dB down for 1-4 s (0.2 s ramps)
Every model hears the same audio. Recovery: from the disturbance's end to the start (in the
keying, not in the output, so the decoder's delay is left out) of the first word after it
that is read right and followed by another read right; a scene where that never happens
counts as the rest of the transmission. Paired by scene; the interval is from resampling
scenes. A model given as path:reset runs with the idle reset of the app's old model (4 s).
"""
import argparse
import difflib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from deepcw_distill import synth  # noqa: E402
from deepcw_distill.synth import FS, KeyingParams, keying_envelope, tone  # noqa: E402
from stream_decode import StreamingDecoder  # noqa: E402

KINDS = ("qrn", "carrier", "fade")
F0 = 800.0
CHUNK = 1536          # samples pushed at a time (one model chunk, 0.48 s)


def scene(seed: int, kind: str):
    r = np.random.default_rng([seed, KINDS.index(kind)])
    kp = KeyingParams(wpm=float(r.uniform(18, 30)))
    words = [synth.callsign(r) if r.random() < 0.3 else synth.random_word(r) for _ in range(60)]
    env, ends = keying_envelope(r, words, kp)
    lead = int(2.0 * FS)
    keep = [i for i, e in enumerate(ends) if e < int(30 * FS)]
    words, ends = words[: keep[-1] + 1], ends[: keep[-1] + 1]
    env = env[: ends[-1] + int(0.01 * FS)]
    # word starts: the first keyed sample after the previous word's end
    starts, prev = [], 0
    for e in ends:
        on = np.flatnonzero(env[prev:e] > 0.5)
        starts.append(prev + int(on[0]) if on.size else prev)
        prev = e
    n = lead + len(env) + int(2.5 * FS)
    snr = float(r.uniform(0, 15))
    amp = float(np.sqrt(4 * 10 ** (snr / 10) * 2500.0 / (FS / 2)))
    sig = np.zeros(n, np.float32)
    sig[lead: lead + len(env)] = amp * env * tone(len(env), F0, 0.0, r)
    noise = r.standard_normal(n).astype(np.float32)
    t0 = lead / FS + float(r.uniform(6, 14))
    a = int(t0 * FS)
    if kind == "qrn":
        L = float(r.uniform(0.5, 2.0))
        b = a + int(L * FS)
        for _ in range(int(L * r.uniform(20, 60))):
            i = int(r.integers(a, b))
            m = int(r.uniform(0.002, 0.03) * FS)
            burst = r.standard_normal(m).astype(np.float32) * np.exp(-np.arange(m) / (m / 4)).astype(np.float32)
            noise[i:i + m] += float(r.uniform(10, 30)) * burst[: n - i]
    elif kind == "carrier":
        b = a + int(r.uniform(1, 5) * FS)
        k = int(0.005 * FS)
        e = np.ones(b - a, np.float32)
        e[:k], e[-k:] = np.linspace(0, 1, k), np.linspace(1, 0, k)
        sig[a:b] += amp * float(r.uniform(1, 3)) * e * tone(b - a, F0 + float(r.uniform(-20, 20)), 0.0, r)
    else:
        b = a + int(r.uniform(1, 4) * FS)
        k = int(0.2 * FS)
        g = np.ones(n, np.float32)
        g[a:b] = 10 ** (-30 / 20)
        g[a - k:a] = np.linspace(1, 10 ** (-30 / 20), k)
        g[b:b + k] = np.linspace(10 ** (-30 / 20), 1, k)
        sig *= g
    audio = synth._normalise(sig + noise)
    starts_s = [(lead + s) / FS for s in starts]
    return audio, words, starts_s, b / FS, (lead + len(env)) / FS


def decode(model: str, reset: bool, audio: np.ndarray) -> list[tuple[str, float]]:
    """Words with the time (s of audio pushed) their last character came out."""
    d = StreamingDecoder(model, reset_after_s=4.0 if reset else None)
    text, times = "", []
    for i in range(0, len(audio), CHUNK):
        out = d.push(audio[i:i + CHUNK])
        text += out
        times += [(i + CHUNK) / FS] * len(out)
    words, cur, t = [], "", 0.0
    for c, tc in zip(text, times):
        if c == " ":
            if cur:
                words.append((cur, t))
            cur = ""
        else:
            cur, t = cur + c, tc
    if cur:
        words.append((cur, t))
    return words


def recovery(ref: list[str], starts: list[float], hyp: list[str], t_end: float, tx_end: float) -> float:
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    ok = set()
    for blk in sm.get_matching_blocks():
        ok.update(range(blk.a, blk.a + blk.size))
    for k in range(len(ref) - 1):
        if starts[k] >= t_end and k in ok and k + 1 in ok:
            return starts[k] - t_end
    return tx_end - t_end


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=path_stream.onnx[:reset]")
    ap.add_argument("--n", type=int, default=40, help="scenes of each kind")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    models = []
    for s in a.models:
        name, path = s.split("=", 1)
        reset = path.endswith(":reset")
        models.append((name, path.removesuffix(":reset"), reset))
    rec = {m[0]: {k: [] for k in KINDS} for m in models}
    for kind in KINDS:
        for i in range(a.n):
            audio, ref, starts, t_end, tx_end = scene(i, kind)
            for name, path, reset in models:
                hyp = [w for w, _ in decode(path, reset, audio)]
                rec[name][kind].append(recovery(ref, starts, hyp, t_end, tx_end))
    rng = np.random.default_rng(0)
    base = models[0][0]
    print(f"recovery (s) after the disturbance: median / 90th percentile; {a.n} scenes each; "
          f"difference against {base} with a 95% interval (scenes resampled)")
    for kind in KINDS:
        print(f"== {kind}")
        x0 = np.array(rec[base][kind])
        for name, _, _ in models:
            x = np.array(rec[name][kind])
            line = f"  {name:10s} {np.median(x):5.2f} / {np.percentile(x, 90):5.2f}"
            if name != base:
                bm, bp = [], []
                for _ in range(a.boot):
                    j = rng.integers(0, len(x), len(x))
                    bm.append(np.median(x[j]) - np.median(x0[j]))
                    bp.append(np.percentile(x[j], 90) - np.percentile(x0[j], 90))
                dm, dp = np.median(x) - np.median(x0), np.percentile(x, 90) - np.percentile(x0, 90)
                line += (f"   median {dm:+.2f} [{np.percentile(bm, 2.5):+.2f}, {np.percentile(bm, 97.5):+.2f}]"
                         f"  p90 {dp:+.2f} [{np.percentile(bp, 2.5):+.2f}, {np.percentile(bp, 97.5):+.2f}]")
            print(line)


if __name__ == "__main__":
    main()
