import sys
sys.path.insert(0, ".")
import cv2, numpy as np, torch
from PIL import Image
from models.spatial_model import SpatialSaliencyModel
from utils.preprocessing import preprocess_image
from evaluation.saliency_metrics import cc_metric

ROOT = "data/DHF1K"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SpatialSaliencyModel(pretrained=False)
model.load_state_dict(torch.load("docs/spatial_v1/weights/spatial_model_v1.pth", map_location="cpu", weights_only=True))
model.to(dev).eval()
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def grab(vid, k):
    cap = cv2.VideoCapture(f"{ROOT}/video/{vid:03d}.AVI")
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, f = cap.read()
    cap.release()
    g = cv2.imread(f"{ROOT}/annotation/{vid:04d}/maps/{k + 1:04d}.png", cv2.IMREAD_GRAYSCALE)
    if not ok or g is None:
        return None
    g = cv2.resize(g, (256, 192), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return f, g

def predict(x):
    with torch.no_grad():
        return torch.cat([model(x[i:i + 20].to(dev)).cpu() for i in range(0, len(x), 20)])

xm, xh, gts = [], [], []
for vid in range(41, 51):
    for k in (60, 160, 260, 360):
        r = grab(vid, k)
        if r is None:
            continue
        f, g = r
        small = cv2.resize(f, (256, 192), interpolation=cv2.INTER_AREA)[..., ::-1].copy()
        xm.append((torch.from_numpy(small).permute(2, 0, 1).float() / 255.0 - mean) / std)
        xh.append(preprocess_image(Image.fromarray(f[..., ::-1].copy())))
        gts.append(torch.from_numpy(g)[None])
xm, xh, gt = torch.stack(xm), torch.stack(xh), torch.stack(gts)
print("frames:", len(xm))
print(f"input difference (mine vs hers): mean {float((xm - xh).abs().mean()):.4f}, max {float((xm - xh).abs().max()):.3f}")

pm, ph = predict(xm), predict(xh)
print(f"prediction difference: mean {float((pm - ph).abs().mean()):.4f} | CC between the two predictions {float(cc_metric(pm, ph).mean()):.3f}")
print(f"CC vs ground truth: my preprocessing {float(cc_metric(pm, gt).mean()):.3f} | her preprocessing {float(cc_metric(ph, gt).mean()):.3f}")

print("\nDoes blurring her predictions raise CC?  (sigma in pixels)")
for s in (0, 2, 4, 6, 8, 12):
    pb = ph if s == 0 else torch.from_numpy(np.stack([cv2.GaussianBlur(p[0].numpy(), (0, 0), s)[None] for p in ph]))
    print(f"  sigma {s:2d}: CC {float(cc_metric(pb, gt).mean()):.3f}")

avg = []
for vid in range(1, 41):
    for k in (50, 150, 250, 350):
        r = grab(vid, k)
        if r is not None:
            avg.append(torch.from_numpy(r[1])[None])
avg_map = torch.stack(avg).mean(0, keepdim=True).expand_as(gt)
print(f"\naverage-of-training-maps baseline CC: {float(cc_metric(avg_map, gt).mean()):.3f}")
print(f"mean brightness: ground truth {float(gt.mean()):.4f}, her predictions {float(ph.mean()):.4f}")
