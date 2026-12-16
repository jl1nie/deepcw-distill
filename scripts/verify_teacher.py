"""Check that the PyTorch teacher and features match ONNX Runtime + the reference preprocessing.

With --compile, also check the teacher as training runs it (`train.py --compile-teacher`,
with --amp bf16 as `--teacher-amp`): compiled, on clips of --durations seconds, against the
fp32 eager teacher: argmax agreement and mean KL(fp32 || compiled) per frame. Which convs the
compiled teacher uses depends on DEEPCW_FAST_CONV (read at import), so compare the plain and
the fast path by running this twice:

    DEEPCW_FAST_CONV=0 python scripts/verify_teacher.py --compile --amp bf16
    DEEPCW_FAST_CONV=1 python scripts/verify_teacher.py --compile --amp bf16
"""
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
ap.add_argument("--compile", action="store_true", help="also check the compiled teacher (see above)")
ap.add_argument("--amp", choices=["bf16", "none"], default="none", help="autocast for the compiled teacher")
ap.add_argument("--durations", default="4,8,12", help="clip lengths (s) for --compile")
ap.add_argument("--clips", type=int, default=16, help="clips per length for --compile")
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

if a.compile:
    from deepcw_distill import model as M
    t = teachers[True].eval()
    tc = torch.compile(t, dynamic=False)
    print(f"compiled teacher, amp {a.amp}, DEEPCW_FAST_CONV={M._FAST_CONV_ENV} (fast convs {'on' if M._FAST_CONV else 'off'})")
    for dur in [float(d) for d in a.durations.split(",")]:
        audio = torch.from_numpy(np.stack([synth.make_clip(rng, duration=dur, snr_db=float(s_)).audio
                                           for s_ in np.linspace(-14, 20, a.clips)])).float().to(a.device)
        with torch.no_grad():
            x = spectrogram(audio, REF_PEAK_FLOOR)
            ref = torch.log_softmax(t(x).float(), -1)
            with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=a.amp == "bf16"):
                out = torch.log_softmax(tc(x).float(), -1)
        kl = (ref.exp() * (ref - out)).sum(-1).mean().item()
        agree = 100 * (ref.argmax(-1) == out.argmax(-1)).float().mean().item()
        print(f"  {dur:4.1f} s: argmax {agree:.2f}%, mean KL {kl:.2e}, max|diff| {(ref - out).abs().max().item():.2e}")
