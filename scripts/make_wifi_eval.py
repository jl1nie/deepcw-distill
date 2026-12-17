"""Build the Wi-Fi evaluation stream for the CoreS3: receiver audio at 8 kHz from
deepcw_distill.rigsim (rig CW filter, AGC, fading, hand and bug keying, noise level changes,
QRM, transmissions joined midway), all scenes in one stream.wav with a manifest.json that
holds each transmission's text and time. docs/ja/wifi_eval.md has the whole procedure.

  python scripts/make_wifi_eval.py --out data/wifi_eval            # the sweep: 25 scenes of 90 s
  python scripts/make_wifi_eval.py --out data/wifi_mix --sweep 0 --random 20 --dur 180
  python scripts/make_wifi_eval.py --out data/wifi_cq --sweep 0 --cq 30 --dur 120   # we call CQ
  python scripts/make_wifi_eval.py --out data/wifi_hard --sweep 0 --hard 20 --dur 120  # a crowded, bad band
  python scripts/make_wifi_eval.py --out data/wifi_tune --sweep 0 --tune 10 --dur 120  # the operator turns the dial

Running-CQ scenes (--cq) also list our own transmissions: `tx` in each scene of the manifest,
and txrx.txt (one "start end" in seconds of the stream a line) for decode_stream --txrx and
fake_radio --txrx, which report them as the radio does over CI-V (1C 00). Tuning scenes (--tune)
write dial.txt ("time frequency" a line, the stream's seconds and Hz, from --freq) for
fake_radio --dial and decode_stream --dial: the frequency CI-V reads as the operator turns.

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
    ap.add_argument("--cq", type=int, default=0, help="running-CQ scenes: we call, stations answer")
    ap.add_argument("--cq-family", default="base", choices=["base", "wide"],
                    help="CQ scenes as first made, or with every guess widened (rigsim.make_cq_scene)")
    ap.add_argument("--cq-policy", default="strongest", choices=["strongest", "first", "closest", "random", "mix"],
                    help="whom we answer among several callers (rigsim.answer_by)")
    ap.add_argument("--hard", type=int, default=0,
                    help="hard scenes: a crowded band, bad conditions together, transmitter quirks")
    ap.add_argument("--qso", type=int, default=0,
                    help="S3 QSO scenes: one chaser taking turns with us (rigsim.qso_conditions)")
    ap.add_argument("--tune", type=int, default=0, help="tuning scenes: the operator goes from station to station")
    ap.add_argument("--strong", type=int, default=0,
                    help="strong-signal scenes: +20 dB, clean, a keyer at 20-45 WPM, overs with prosigns")
    ap.add_argument("--lead", type=int, default=0,
                    help="lead triples: one over after ~4 s of noise, after 13 s more noise, and after a "
                         "13 s carrier, from the same seed (scored by compare_models.py's 'before')")
    ap.add_argument("--empty", type=int, default=0,
                    help="scenes with no station, as many of each kind (flat, qrn, steps, carriers): "
                         "what a model reads when nothing is there (scored by scripts/count_false.py)")
    ap.add_argument("--freq", type=int, default=7_023_000, help="the dial at the start of each tuning scene, Hz (dial.txt)")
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
    plan += [(f"cq{i:02d}", rigsim.cq_conditions(r)) for i in range(a.cq)]
    for _, c in plan:
        if "fading" in c and _.startswith("cq") and (a.cq_family != "base" or a.cq_policy != "strongest"):
            c.update(family=a.cq_family, policy=a.cq_policy)
    plan += [(f"hard{i:02d}", rigsim.hard_conditions(r)) for i in range(a.hard)]
    plan += [(f"tune{i:02d}", rigsim.tune_conditions(r)) for i in range(a.tune)]
    plan += [(f"qso{i:02d}", rigsim.qso_conditions(r)) for i in range(a.qso)]
    plan += [(f"strong{i:02d}", rigsim.strong_conditions(r)) for i in range(a.strong)]
    for i in range(a.lead):
        c = rigsim.lead_conditions(r)
        plan += [(f"lead{i:02d}{tag}", {**c, "pair": i, "lead": kind, "lead_s": s})
                 for tag, kind, s in (("n0", "noise", 0.0), ("n13", "noise", 13.0), ("c13", "carrier", 13.0))]
    plan += [(f"empty_{k}{i:02d}", rigsim.empty_conditions(k, r)) for k in rigsim.EMPTY_KINDS for i in range(a.empty)]
    parts, scenes, t = [], [], 0.0
    txrx: list[tuple[float, float]] = []
    dial: list[tuple[float, float]] = []
    for i, (name, cond) in enumerate(plan):
        make = (rigsim.make_cq_scene if name.startswith("cq") else
                rigsim.make_hard_scene if name.startswith(("hard", "qso")) else
                rigsim.make_tune_scene if name.startswith("tune") else
                rigsim.make_lead_scene if name.startswith(("strong", "lead")) else
                rigsim.make_empty_scene if name.startswith("empty") else rigsim.make_scene)
        # the scenes of a lead triple share their seed; a lead scene is cut after its last over
        seed = [a.seed, 100_000 + cond["pair"]] if "pair" in cond else [a.seed, i]
        sc = make(np.random.default_rng(seed), cond, a.dur, a.pitch)
        dur = len(sc.audio) / rigsim.FS
        txrx += [(t + t0, t + t1) for t0, t1 in sc.ours]
        dial += [(t + t0, a.freq + f) for t0, f in sc.dial]
        parts.append(sc.audio)
        m = sc.manifest()
        m.update(name=name, offset_s=round(t, 3), dur_s=round(dur, 3))
        scenes.append(m)
        if a.per_scene:
            write_wav(out / f"{i:02d}_{name.replace('=', '_')}.wav", sc.audio)
        n_t = sum(1 for x in sc.txs if x.target)
        print(f"{i:2d} {name:20s} {n_t} transmissions, {sum(len(x.text) for x in sc.txs if x.target)} chars"
              f"{', clipped %.2f%%' % (100 * sc.clipped) if sc.clipped else ''}")
        t += dur
    write_wav(out / "stream.wav", np.concatenate(parts))
    if dial:
        (out / "dial.txt").write_text("".join(f"{t0:.3f} {f:.0f}\n" for t0, f in dial))
    if txrx:
        (out / "txrx.txt").write_text("".join(f"{t0:.3f} {t1:.3f}\n" for t0, t1 in txrx))
    (out / "manifest.json").write_text(json.dumps(
        {"fs": rigsim.FS, "pitch": a.pitch, "seed": a.seed, "dur_s": round(t, 3), "scenes": scenes}, indent=1))
    print(f"{out / 'stream.wav'}: {len(scenes)} scenes, {t / 60:.1f} min")


if __name__ == "__main__":
    main()
