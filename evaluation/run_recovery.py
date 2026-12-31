import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np, torch
from models.mobilenet_backbone import MobileNetV3Backbone
from models.fake_backbone import TinyDecoder
from models.temporal_saliency import TemporalSaliencyModel
from motion.optical_flow import compute_flow, flow_to_tensor
from scene_detection.histogram_cut import detect_cuts
from evaluation.cut_recovery import cut_recovery_time

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="DHF1K folder that contains video\\")
ap.add_argument("--ckpt", default="checkpoints/full_best.pt")
ap.add_argument("--n", type=int, default=60, help="frames per shot")
ap.add_argument("--tol", type=float, default=0.02)
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
bb = MobileNetV3Backbone(pretrained=True)
model = TemporalSaliencyModel(bb, TinyDecoder(32), bb.out_channels, 32).to(dev)
model.load_state_dict(torch.load(a.ckpt, map_location=dev)["model"])
model.eval()

def read(vid, n):
    cap = cv2.VideoCapture(os.path.join(a.root, "video", f"{vid:03d}.AVI"))
    out = []
    while len(out) < n:
        ok, f = cap.read()
        if not ok: break
        out.append(cv2.resize(f, (224, 224)))
    return out

def run(frames_bgr, resets):
    T = len(frames_bgr)
    rgb = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr])
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).to(dev)
    fl = [torch.zeros(1, 2, 7, 7)]
    for i in range(1, T):
        fl.append(flow_to_tensor(compute_flow(frames_bgr[i], frames_bgr[i - 1]), 7, 7))
    fl = torch.cat(fl).unsqueeze(0).to(dev)
    r = torch.zeros(1, T, dtype=torch.bool)
    for c in resets: r[0, c] = True
    with torch.no_grad():
        return model(x, fl, r.to(dev))[0].cpu()   # (T,1,H,W)

pairs = [(41, 42), (43, 44), (45, 46), (47, 48), (49, 50), (42, 43), (44, 45), (46, 47)]
rows = []
for va, vb in pairs:
    A, B = read(va, a.n), read(vb, a.n)
    if len(A) < a.n or len(B) < a.n: continue
    st = A + B
    cuts, _ = detect_cuts(st)
    alone = run(B, [])
    with_reset = run(st, cuts)
    no_reset = run(st, [])
    r1 = cut_recovery_time(with_reset, alone, a.n, tol=a.tol)
    r2 = cut_recovery_time(no_reset, alone, a.n, tol=a.tol)
    rows.append((r1, r2))
    print(f"videos {va}+{vb}: detected cuts {cuts} | recovery WITH reset {r1} | WITHOUT reset {r2}")

def summ(xs):
    ok = [x for x in xs if x is not None]
    return f"mean {np.mean(ok):.1f} frames, never recovered {len(xs)-len(ok)}/{len(xs)}" if ok else f"never recovered {len(xs)}/{len(xs)}"
print("\nWITH reset   :", summ([r[0] for r in rows]))
print("WITHOUT reset:", summ([r[1] for r in rows]))
print("Target: 2 frames or fewer")
