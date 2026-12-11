"""Check that the PyTorch teacher and features match ONNX Runtime + the reference preprocessing."""
import argparse, sys
from pathlib import Path
import numpy as np, torch, onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepcw_distill.teacher import load_teacher
from deepcw_distill.features import spectrogram, REF_PEAK_FLOOR
from deepcw_distill import synth

ap = argparse.ArgumentParser()
ap.add_argument("--onnx", default="third_party/deepcw-engine/model.onnx")
ap.add_argument("--engine", default="third_party/deepcw-engine")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()

sys.path.insert(0, str(Path(a.engine) / "examples/python"))
import json
from decode_morse import audio_to_spectrogram
meta = json.load(open(Path(a.engine) / "model.onnx.json"))

rng = np.random.default_rng(0)
sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
teachers = {fq: load_teacher(a.onnx, fake_quant=fq).to(a.device) for fq in (True, False)}
for snr in (30.0, 10.0, -8.0, -14.0):
    clip = synth.make_clip(rng, duration=11.0, snr_db=snr)
    ref_spec = audio_to_spectrogram(clip.audio, meta)
    spec = spectrogram(torch.from_numpy(clip.audio)[None], REF_PEAK_FLOOR).numpy()
    ref = sess.run(None, {"spectrogram": ref_spec})[0]
    line = f"SNR {snr:+.0f} dB: features max|diff| {np.abs(spec - ref_spec).max():.1e}"
    for fq, t in teachers.items():
        with torch.no_grad():
            out = t(torch.from_numpy(ref_spec).to(a.device)).cpu().numpy()
        line += f" | fake_quant={fq}: max|diff| {np.abs(out - ref).max():.1e}, argmax {100 * (out.argmax(-1) == ref.argmax(-1)).mean():.2f}%"
    print(line)
