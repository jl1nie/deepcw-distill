"""Check that the PyTorch teacher and features match ONNX Runtime + the reference preprocessing."""
import argparse, sys
from pathlib import Path
import numpy as np, torch, onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepcw_distill.teacher import load_teacher
from deepcw_distill.features import spectrogram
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
clip = synth.make_clip(rng, duration=11.0, snr_db=-8.0)
ref_spec = audio_to_spectrogram(clip.audio, meta)
spec = spectrogram(torch.from_numpy(clip.audio)[None]).numpy()
print("features   max|diff| =", float(np.abs(spec - ref_spec).max()))

sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
ref = sess.run(None, {"spectrogram": ref_spec})[0]
for fq in (True, False):
    t = load_teacher(a.onnx, fake_quant=fq).to(a.device)
    with torch.no_grad():
        out = t(torch.from_numpy(ref_spec).to(a.device)).cpu().numpy()
    agree = (out.argmax(-1) == ref.argmax(-1)).mean()
    print(f"teacher fake_quant={fq}: max|diff| = {np.abs(out-ref).max():.2e}, argmax agreement = {agree*100:.2f}%")
print("text:", clip.text)
