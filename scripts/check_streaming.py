"""Check that chunk-by-chunk inference equals the full-sequence model (PyTorch and ONNX)."""
import argparse, sys, tempfile, time
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepcw_distill.model import ConformerCTC, make_config
from deepcw_distill.streaming import StreamingStep, export_streaming_onnx

ap = argparse.ArgumentParser()
ap.add_argument("--preset", default="st96")
ap.add_argument("--checkpoint", help="optional trained checkpoint (best.pt)")
ap.add_argument("--chunks", type=int, default=30)
ap.add_argument("--num-classes", type=int, default=None, help="46: prosign tokens")
a = ap.parse_args()

torch.manual_seed(0)
if a.checkpoint:
    from deepcw_distill.export import load_checkpoint
    model = load_checkpoint(a.checkpoint)
else:
    model = ConformerCTC(make_config(a.preset, num_classes=a.num_classes))
    # give BatchNorms non-trivial statistics
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                mod.running_mean.uniform_(-0.5, 0.5); mod.running_var.uniform_(0.5, 2.0)
model.eval()
step = StreamingStep(model)
C = step.C
spec = torch.rand(1, 1, 2 * C * a.chunks, model.cfg.freq_bins) * 3

with torch.no_grad():
    full = model(spec)
    if model.cfg.num_classes > 42:      # prosign tokens: the streaming step folds to 42 classes
        from deepcw_distill.prosign import Fold42
        full = Fold42()(full)[0]
    full = full[0]
    state = step.init_state(1)
    outs = []
    LA = model.cfg.lookahead_chunks
    # with look-ahead the output lags one chunk: compare the first chunks-LA chunks
    for i in range(a.chunks):
        lp, *state = step(spec[:, :, 2 * C * i: 2 * C * (i + 1)], *state)
        outs.append(lp[0])
    stream = torch.cat(outs[LA:])
    full = full[: len(stream)]
print(f"torch  full vs streaming: max|diff| {float((full - stream).abs().max()):.2e}, "
      f"argmax agreement {100 * float((full.argmax(-1) == stream.argmax(-1)).float().mean()):.2f}%")

import onnxruntime as ort
with tempfile.TemporaryDirectory() as d:
    p = str(Path(d) / "stream.onnx")
    names = export_streaming_onnx(model, p)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
    st = [s.numpy() for s in step.init_state(1)]
    outs, t = [], 0.0
    for i in range(a.chunks):
        feed = {"spectrogram": spec[:, :, 2 * C * i: 2 * C * (i + 1)].numpy()}
        feed.update({f"in_{n}": v for n, v in zip(names, st)})
        t0 = time.perf_counter()
        res = sess.run(None, feed)
        t += time.perf_counter() - t0
        outs.append(res[0][0]); st = res[1:]
    onnx_stream = np.concatenate(outs[LA:])
    print(f"onnx   streaming vs torch full: max|diff| {np.abs(onnx_stream - full.numpy()).max():.2e}")
    chunk_s = C * 0.03
    print(f"onnx   {1000 * t / a.chunks:.2f} ms per chunk ({chunk_s:.2f} s of audio), 1 thread "
          f"-> {1000 * t / a.chunks / chunk_s:.1f} ms per second of audio")
