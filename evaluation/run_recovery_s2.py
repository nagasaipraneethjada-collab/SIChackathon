import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np, torch
from models.spatial_model import SpatialSaliencyModel
from models.temporal_spatial import TemporalSpatialModel
from motion.optical_flow import compute_flow, flow_to_tensor
from scene_detection.histogram_cut import detect_cuts
from evaluation.cut_recovery import cut_recovery_time

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/DHF1K")
ap.add_argument("--ckpt", default="checkpoints/s2n_l5_best.pt")
ap.add_argument("--n", type=int, default=60, help="frames per shot")
ap.add_argument("--tols", type=float, nargs="+", default=[0.05, 0.02])
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
sp = SpatialSaliencyModel(pretrained=False)
sp.load_state_dict(torch.load("docs/spatial_v1/weights/spatial_model_v1.pth", map_location="cpu", weights_only=True))
model = TemporalSpatialModel(sp, hid_ch=64)
model.load_state_dict(torch.load(a.ckpt, map_location="cpu")["model"])
model.to(dev).eval()

def read(vid, n):
    cap = cv2.VideoCapture(os.path.join(a.root, "video", f"{vid:03d}.AVI"))
    out = []
    while len(out) < n:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(f, (256, 192), interpolation=cv2.INTER_AREA))
    return out

def run(frames_bgr, resets):
    T = len(frames_bgr)
    rgb = np.stack([f[..., ::-1] for f in frames_bgr]).copy()
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).to(dev)
    fl = [torch.zeros(1, 2, 6, 8)]
    for i in range(1, T):
        fl.append(flow_to_tensor(compute_flow(frames_bgr[i], frames_bgr[i - 1]), 6, 8))
    fl = torch.cat(fl).unsqueeze(0).to(dev)
    r = torch.zeros(1, T, dtype=torch.bool)
    for c in resets:
        r[0, c] = True
    with torch.no_grad():
        s = model(x, fl, r.to(dev))[0].cpu()                   # (T,1,H,W)
    return s / (s.mean(dim=(1, 2, 3), keepdim=True) + 1e-6)    # scale-free

pairs = [(601, 602), (603, 604), (605, 606), (607, 608), (609, 610), (611, 612), (613, 614), (615, 616)]
rows = {t: [] for t in a.tols}
for va, vb in pairs:
    A, B = read(va, a.n), read(vb, a.n)
    if len(A) < a.n or len(B) < a.n:
        continue
    st = A + B
    cuts, _ = detect_cuts(st)
    alone = run(B, [])
    with_reset = run(st, cuts)
    no_reset = run(st, [])
    line = f"videos {va}+{vb}: cuts {cuts}"
    for t in a.tols:
        r1 = cut_recovery_time(with_reset, alone, a.n, tol=t)
        r2 = cut_recovery_time(no_reset, alone, a.n, tol=t)
        rows[t].append((r1, r2))
        line += f" | tol {t}: with reset {r1}, without {r2}"
    print(line)

def summ(xs):
    ok = [x for x in xs if x is not None]
    if not ok:
        return f"never recovered {len(xs)}/{len(xs)}"
    return f"mean {np.mean(ok):.1f} frames, never recovered {len(xs) - len(ok)}/{len(xs)}"

for t in a.tols:
    print(f"\ntol {t}:")
    print("  WITH reset   :", summ([r[0] for r in rows[t]]))
    print("  WITHOUT reset:", summ([r[1] for r in rows[t]]))
print("Target: 2 frames or fewer")
