import argparse, time, os
import numpy as np, torch, torch.nn as nn
from models.spatial_model import SpatialSaliencyModel
from models.temporal_spatial import TemporalSpatialModel

H, W = 192, 256

class Streaming(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, frame, flow, reset, h_prev):
        m = self.m
        f = m.spatial.encode((frame - m.mean) / m.std)
        h_new = m.gru.step(m.proj_in(f), h_prev, flow, reset)
        sal = m.spatial.decode(f + m.proj_out(h_new), output_size=(H, W))
        return sal, h_new

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="docs/temporal_v2/weights/temporal_spatial_v2_seed0.pth")
ap.add_argument("--out", default="results/exports/temporal_spatial_stream_v2_seed0.onnx")
a = ap.parse_args()

m = TemporalSpatialModel(SpatialSaliencyModel(pretrained=False), hid_ch=64)
sd = torch.load(a.ckpt, map_location="cpu")
if isinstance(sd, dict) and "model" in sd:
    sd = sd["model"]
m.load_state_dict(sd)
m.eval()
hc = m.gru.hid_ch
sm = Streaming(m).eval()

frame = torch.rand(1, 3, H, W)
flow = torch.zeros(1, 2, 6, 8)
reset = torch.ones(1, dtype=torch.bool)
h0 = torch.zeros(1, hc, 6, 8)
args = (frame, flow, reset, h0)
kw = dict(input_names=["frame", "flow", "reset", "h_prev"],
          output_names=["saliency", "h_new"], opset_version=17)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
try:
    torch.onnx.export(sm, args, a.out, dynamo=False, **kw)
except Exception as e:
    print("legacy exporter failed:", repr(e)[:300])
    torch.onnx.export(sm, args, a.out, **kw)
print("exported:", a.out, "| size MB: %.2f" % (os.path.getsize(a.out) / 1e6))

import onnxruntime as ort
sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
T = 8
frames = torch.rand(1, T, 3, H, W)
flows = torch.randn(1, T, 2, 6, 8) * 0.5
flows[:, 0] = 0
resets = torch.zeros(1, T, dtype=torch.bool)
resets[0, 0] = True
resets[0, 5] = True
with torch.no_grad():
    ref = m(frames, flows, resets)
h = np.zeros((1, hc, 6, 8), np.float32)
diffs = []
for t in range(T):
    sal, h = sess.run(None, {"frame": frames[:, t].numpy(), "flow": flows[:, t].numpy(),
                             "reset": resets[:, t].numpy(), "h_prev": h})
    diffs.append(float(np.abs(sal - ref[:, t].numpy()).max()))
print("max abs diff per frame:", ["%.1e" % d for d in diffs])
print("MATCH" if max(diffs) < 1e-4 else "MISMATCH", "(max %.1e)" % max(diffs))

feed = {"frame": frame.numpy(), "flow": flow.numpy(), "reset": np.zeros(1, bool), "h_prev": h}
for _ in range(10):
    sess.run(None, feed)
t0 = time.time()
for _ in range(100):
    sess.run(None, feed)
print("ONNX Runtime CPU: %.1f ms per frame" % ((time.time() - t0) * 10))
