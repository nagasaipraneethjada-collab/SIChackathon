import sys, argparse, os
sys.path.insert(0, ".")
import cv2, numpy as np, torch
from models.spatial_model import SpatialSaliencyModel
from models.temporal_spatial import TemporalSpatialModel
from motion.optical_flow import compute_flow, flow_to_tensor
from scene_detection.histogram_cut import detect_cuts

ap = argparse.ArgumentParser()
ap.add_argument("--video", default="data/DHF1K/video/605.AVI")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--n", type=int, default=240)
ap.add_argument("--ckpt", default="docs/temporal_v2/weights/temporal_spatial_v2_seed0.pth")
ap.add_argument("--out", default="results/reframe_demo.mp4")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

def load(ckpt):
    sp = SpatialSaliencyModel(pretrained=False)
    sp.load_state_dict(torch.load("docs/spatial_v1/weights/spatial_model_v1.pth", map_location="cpu", weights_only=True))
    m = TemporalSpatialModel(sp, hid_ch=64)
    if ckpt:
        m.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    return m.to(dev).eval()

def run(m, small_bgr, flows, resets):
    rgb = np.stack([f[..., ::-1] for f in small_bgr]).copy()
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).to(dev)
    r = torch.zeros(1, len(small_bgr), dtype=torch.bool)
    for c in resets:
        r[0, c] = True
    with torch.no_grad():
        return m(x, flows, r.to(dev))[0, :, 0].cpu().numpy()      # (N, 192, 256)

XS = np.arange(256)[None, None, :]
def centroid_x(sal):
    w = sal ** 3
    return (w * XS).sum(axis=(1, 2)) / (w.sum(axis=(1, 2)) + 1e-9)

def ema(v, alpha=0.15):
    out = np.copy(v)
    for i in range(1, len(v)):
        out[i] = alpha * v[i] + (1 - alpha) * out[i - 1]
    return out

cap = cv2.VideoCapture(a.video)
cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
frames = []
while len(frames) < a.n:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
cap.release()
N = len(frames)
H, W = frames[0].shape[:2]
cw = int(round(H * 9 / 16))
small = [cv2.resize(f, (256, 192), interpolation=cv2.INTER_AREA) for f in frames]
cuts, _ = detect_cuts(small)
print(f"{N} frames, crop {cw}x{H}, cuts at {cuts}")

fl = [torch.zeros(1, 2, 6, 8)]
for i in range(1, N):
    fl.append(flow_to_tensor(compute_flow(small[i], small[i - 1]), 6, 8))
flows = torch.cat(fl).unsqueeze(0).to(dev)

sal_sp = run(load(None), small, flows, [])
sal_tp = run(load(a.ckpt), small, flows, cuts)
cx_sp, cx_tp = centroid_x(sal_sp) * W / 256, centroid_x(sal_tp) * W / 256
cx_ema = ema(cx_sp)
left = lambda cx: np.clip(cx - cw / 2, 0, W - cw)
l_sp, l_tp, l_ema = left(cx_sp), left(cx_tp), left(cx_ema)

skip = set(cuts)
def jitter(l):
    d = np.abs(np.diff(l))
    keep = [i for i in range(len(d)) if (i + 1) not in skip]
    return float(d[keep].mean())
j_sp, j_ema, j_tp = jitter(l_sp), jitter(l_ema), jitter(l_tp)
print(f"crop jitter (average px moved per frame):")
print(f"  spatial model only          {j_sp:.2f}")
print(f"  spatial model + smoothing   {j_ema:.2f}")
print(f"  with temporal module        {j_tp:.2f}   ({100 * (j_tp / j_sp - 1):+.0f}% vs spatial only)")

import re
vid = int(re.search(r"(\d+)", os.path.basename(a.video)).group(1))
gt = []
for i in range(N):
    g = cv2.imread(f"data/DHF1K/annotation/{vid:04d}/maps/{a.start + i + 1:04d}.png", cv2.IMREAD_GRAYSCALE)
    gt.append(cv2.resize(g, (256, 192), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0 if g is not None else np.zeros((192, 256), np.float32))
l_gt = left(centroid_x(np.stack(gt)) * W / 256)
l_tp_ema = left(ema(cx_tp))
def track(l):
    e = np.abs(l - l_gt)
    return float(np.delete(e, list(skip)).mean()) if skip else float(e.mean())
print("\ncrop jitter vs tracking error (px, lower is better for both):")
for name, l in (("spatial only", l_sp), ("spatial + smoothing", l_ema), ("temporal module", l_tp), ("temporal module + smoothing", l_tp_ema)):
    print(f"  {name:28s} jitter {jitter(l):5.2f}   tracking error {track(l):6.1f}")

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (cw * 4, H * 2))
for i, f in enumerate(frames):
    panels = []
    for l, label, color in ((l_sp, "Spatial model only", (60, 60, 230)), (l_tp, "With temporal module", (60, 200, 60))):
        x0 = int(round(l[i]))
        p = cv2.resize(f[:, x0:x0 + cw], (cw * 2, H * 2), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(p, (0, 0), (cw * 2, 44), (0, 0, 0), -1)
        cv2.putText(p, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        panels.append(p)
    vw.write(np.hstack(panels))
vw.release()
print("video saved:", a.out)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(9, 3.2))
    plt.plot(l_sp, label=f"spatial only (jitter {j_sp:.1f})", color="tab:red", lw=1)
    plt.plot(l_ema, label=f"spatial + smoothing ({j_ema:.1f})", color="tab:orange", lw=1)
    plt.plot(l_tp, label=f"temporal module ({j_tp:.1f})", color="tab:green", lw=1.6)
    for c in cuts:
        plt.axvline(c, color="gray", ls="--", lw=0.8)
    plt.xlabel("frame")
    plt.ylabel("crop left edge (px)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/reframe_trajectory.png", dpi=150)
    print("plot saved: results/reframe_trajectory.png")
except Exception as e:
    print("plot skipped:", e)
