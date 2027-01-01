import sys, argparse
sys.path.insert(0, ".")
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from datasets.dhf1k import DHF1KClips
from evaluation.saliency_metrics import cc_metric, sim_metric, kl_metric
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
ap.add_argument("--bs", type=int, default=2)
a = ap.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
base = DHF1KClips("data/DHF1K", list(range(a.first_video, a.last_video + 1)), a.T, size=(192, 256))
base.items = base.items[::a.clip_step]
data = Stage2Clips(base, f"cache/s2eval_{a.first_video}-{a.last_video}_T{a.T}_s{a.clip_step}")
for i in tqdm(range(len(data)), desc="caching flow"):
    data[i]
loader = DataLoader(data, batch_size=a.bs)
print("clips:", len(data))

def load(ckpt):
    sp = SpatialSaliencyModel(pretrained=False)
    sp.load_state_dict(torch.load("docs/spatial_v1/weights/spatial_model_v1.pth", map_location="cpu", weights_only=True))
    m = TemporalSpatialModel(sp, hid_ch=64)
    if ckpt:
        m.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    return m.to(dev).eval()

rows = {}
for name, ck in (("spatial model only", None), ("with temporal module", a.ckpt)):
    m = load(ck)
    acc = dict(cc=0.0, sim=0.0, kl=0.0, flick=0.0, mean=0.0, std=0.0)
    n = 0
    with torch.no_grad():
        for batch in loader:
            frames, gt = batch["frames"].to(dev), batch["gt"].to(dev)
            ff, fl, rs = batch["flows_feat"].to(dev), batch["flows_loss"].to(dev), batch["resets"].to(dev)
            sal = m(frames, ff, rs)
            b, t = sal.shape[:2]
            sf, gf = sal.flatten(0, 1), gt.flatten(0, 1)
            small = F.interpolate(sf, size=LOSS_HW, mode="bilinear", align_corners=False).view(b, t, 1, *LOSS_HW)
            small = small / (small.mean(dim=(2, 3, 4), keepdim=True) + 1e-6)
            acc["flick"] += sum(float(temporal_consistency_loss(small[:, k], small[:, k - 1], fl[:, k], rs[:, k])) for k in range(1, t)) / (t - 1)
            acc["cc"] += float(cc_metric(sf, gf).mean())
            acc["sim"] += float(sim_metric(sf, gf).mean())
            acc["kl"] += float(kl_metric(sf, gf).mean())
            acc["mean"] += float(sf.mean())
            acc["std"] += float(sf.flatten(1).std(dim=1).mean())
            n += 1
    rows[name] = {k: v / n for k, v in acc.items()}

print(f"\nLegacy clip-based validation videos {a.first_video}-{a.last_video}, {len(data)} clips")
print(f"{'':22s} {'CC':>7s} {'SIM':>7s} {'KL':>7s} {'flicker':>8s} {'mean':>7s} {'std':>7s}")
for name, r in rows.items():
    print(f"{name:22s} {r['cc']:7.3f} {r['sim']:7.3f} {r['kl']:7.3f} {r['flick']:8.4f} {r['mean']:7.4f} {r['std']:7.4f}")
s, t = rows["spatial model only"], rows["with temporal module"]
print(f"\nflicker change: {100 * (t['flick'] / s['flick'] - 1):+.1f}%   CC change: {t['cc'] - s['cc']:+.3f}")
