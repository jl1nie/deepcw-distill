"""Decode a Wi-Fi evaluation stream (scripts/make_wifi_eval.py) on the host, one scene per
process, and join the logs in order: the same `[text]` log decode_stream writes for the whole
stream, in a fraction of the time (score it with scripts/score_wifi_eval.py as before).

Each scene starts the decoder cold (its own process), where one run over the whole stream
carries the previous scene's state into it. Every scene opens with our own transmission, after
which the front end starts afresh anyway, so the two should score alike: check once per change
of front end against a whole-stream run before trusting small differences.

  python scripts/decode_parallel.py data/wifi_cq export/s3L2.dcwt data/wifi_cq/host_x.log \\
      -- --reset 0 --rx-pitch
"""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", type=Path, help="folder with stream.wav, manifest.json and (optionally) txrx.txt")
    ap.add_argument("blob", type=Path, help="the model's .dcwt")
    ap.add_argument("out", type=Path, help="the joined log")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--bin", type=Path, default=Path(os.environ.get(
        "DECODE_STREAM", ROOT / "embedded/target/release/examples/decode_stream")),
        help="decode_stream binary (env DECODE_STREAM)")
    ap.add_argument("--scenes", type=Path, help="also write each scene's own log here, as <name>.log")
    ap.add_argument("extra", nargs="*", help="flags for decode_stream (after --)")
    a = ap.parse_args()

    m = json.load(open(a.corpus / "manifest.json"))
    txrx_path = a.corpus / "txrx.txt"
    txrx = [tuple(map(float, l.split())) for l in open(txrx_path)] if txrx_path.exists() else None
    audio, fs = sf.read(a.corpus / "stream.wav", dtype="int16")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def run(i: int, sc: dict) -> str:
            t0, dur = sc["offset_s"], sc["dur_s"]
            wav = tmp / f"{i:03d}.wav"
            sf.write(wav, audio[int(t0 * fs): int((t0 + dur) * fs)], fs, subtype="PCM_16")
            cmd = [str(a.bin), str(wav), "--blob", str(a.blob)]
            if txrx is not None:
                tx = tmp / f"{i:03d}.txt"
                with open(tx, "w") as f:
                    for s, e in txrx:
                        if e > t0 and s < t0 + dur:
                            f.write(f"{max(s - t0, 0.0):.3f} {min(e - t0, dur):.3f}\n")
                cmd += ["--txrx", str(tx)]
            p = subprocess.run(cmd + a.extra, capture_output=True, text=True)
            if p.returncode != 0:
                sys.exit(f"scene {sc['name']}: {p.stderr[-2000:]}")
            return p.stdout

        with cf.ThreadPoolExecutor(a.jobs) as ex:
            logs = list(ex.map(lambda x: run(*x), enumerate(m["scenes"])))
    a.out.write_text("".join(logs))
    if a.scenes:
        a.scenes.mkdir(parents=True, exist_ok=True)
        for sc, log in zip(m["scenes"], logs):
            (a.scenes / f"{sc['name']}.log").write_text(log)


if __name__ == "__main__":
    main()
