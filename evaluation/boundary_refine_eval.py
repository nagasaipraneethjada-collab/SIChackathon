import sys, argparse
sys.path.insert(0, ".")
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from datasets.dhf1k import DHF1KClips
from evaluation.saliency_metrics import cc_metric
from models.spatial_model import SpatialSaliencyModel
from models.temporal_spatial import TemporalSpatialModel
from training.stage2_data import Stage2Clips, LOSS_HW
from training.temporal_loss import temporal_consistency_loss

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="docs/temporal_v2/weights/temporal_spatial_v2_seed0.pth")
ap.add_argument("--first-video", type=int, default=601)
ap.add_argument("--last-video", type=int, default=700)
ap.add_argument("--clip-step", type=int, default=4)
ap.add_argument("--T", type=int, default=8)
ap.add_argument("--radius", type=int, default=6)
ap.add_argument("--eps", type=float, default=0.01)
ap.add_argument("--q", type=float, default=0.25)
ap.add_argument("--tol", type=int, default=2)
a = ap.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
base = DHF1KClips("data/DHF1K", list(range(a.first_video, a.last_video + 1)), a.T, size=(192, 256))
base.items = base.items[::a.clip_step]
data = Stage2Clips(base, f"cache/s2eval_{a.first_video}-{a.last_video}_T{a.T}_s{a.clip_step}")
loader = DataLoader(data, batch_size=2)
print("clips:", len(data))

def load(ckpt):
    sp = SpatialSaliencyModel(pretrained=False)
    sp.load_state_dict(torch.load("docs/spatial_v1/weights/spatial_model_v1.pth", map_location="cpu", weights_only=True))
    m = TemporalSpatialModel(sp, hid_ch=64)
    if ckpt:
        m.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    return m.to(dev).eval()

def box(x, r):
    return F.avg_pool2d(x, 2 * r + 1, stride=1, padding=r, count_include_pad=False)

def guided(I, p, r, eps):
    mI, mp = box(I, r), box(p, r)
    cov = box(I * p, r) - mI * mp
    var = box(I * I, r) - mI * mI
    aa = cov / (var + eps)
    bb = mp - aa * mI
    return (box(aa, r) * I + box(bb, r)).clamp(min=0)

def top_mask(x, q):
    mx = x.flatten(1).max(dim=1)[0].view(-1, 1, 1, 1)
    return (x >= q * mx).float()

def contour(b):
    return (b + F.max_pool2d(-b, 3, 1, 1)).clamp(0, 1)

def bscore(pred, gt, q, tol):
    pb, gb = contour(top_mask(pred, q)), contour(top_mask(gt, q))
    k = 2 * tol + 1
    gd, pd = F.max_pool2d(gb, k, 1, tol), F.max_pool2d(pb, k, 1, tol)
    prec = (pb * gd).flatten(1).sum(1) / pb.flatten(1).sum(1).clamp(min=1)
    rec = (gb * pd).flatten(1).sum(1) / gb.flatten(1).sum(1).clamp(min=1)
    return 2 * prec * rec / (prec + rec).clamp(min=1e-8)

def flicker(sal, fl, rs):
    b, t = sal.shape[:2]
    small = F.interpolate(sal.flatten(0, 1), size=LOSS_HW, mode="bilinear", align_corners=False).view(b, t, 1, *LOSS_HW)
    small = small / (small.mean(dim=(2, 3, 4), keepdim=True) + 1e-6)
    return sum(float(temporal_consistency_loss(small[:, k], small[:, k - 1], fl[:, k], rs[:, k])) for k in range(1, t)) / (t - 1)

ms, mt = load(None), load(a.ckpt)
names = ["spatial only", "spatial + guided filter", "temporal", "temporal + guided filter"]
acc = {n: dict(cc=0.0, bf=0.0, fl=0.0) for n in names}
n = 0
with torch.no_grad():
    for batch in tqdm(loader, desc="eval"):
        frames, gt = batch["frames"].to(dev), batch["gt"].to(dev)
        ff, fl, rs = batch["flows_feat"].to(dev), batch["flows_loss"].to(dev), batch["resets"].to(dev)
        b, t = frames.shape[:2]
        gf = gt.flatten(0, 1)
        fr = frames.flatten(0, 1)
        gray = (0.299 * fr[:, 0:1] + 0.587 * fr[:, 1:2] + 0.114 * fr[:, 2:3])
        s_sal, t_sal = ms(frames, ff, rs), mt(frames, ff, rs)
        outs = {}
        outs["spatial only"] = s_sal
        outs["spatial + guided filter"] = guided(gray, s_sal.flatten(0, 1), a.radius, a.eps).view_as(s_sal)
        outs["temporal"] = t_sal
        outs["temporal + guided filter"] = guided(gray, t_sal.flatten(0, 1), a.radius, a.eps).view_as(t_sal)
        for name in names:
            sal = outs[name]
            sf = sal.flatten(0, 1)
            acc[name]["cc"] += float(cc_metric(sf, gf).mean())
            acc[name]["bf"] += float(bscore(sf, gf, a.q, a.tol).mean())
            acc[name]["fl"] += flicker(sal, fl, rs)
        n += 1

print("\nvideos %d-%d, %d clips, guided filter radius %d eps %g, boundary F-score at %.0f%% of map max, tolerance %d px" % (a.first_video, a.last_video, len(data), a.radius, a.eps, 100 * a.q, a.tol))
print("%-26s %7s %9s %9s" % ("", "CC", "boundaryF", "flicker"))
for name in names:
    r = acc[name]
    print("%-26s %7.3f %9.3f %9.4f" % (name, r["cc"] / n, r["bf"] / n, r["fl"] / n))
