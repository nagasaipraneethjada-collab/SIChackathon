import sys
sys.path.insert(0, ".")
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from datasets.dhf1k import DHF1KClips
from evaluation.saliency_metrics import cc_metric
from models.spatial_model import SpatialSaliencyModel
from models.temporal_spatial import TemporalSpatialModel
from training.stage2_data import Stage2Clips, LOSS_HW
from training.temporal_loss import temporal_consistency_loss

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
base = DHF1KClips("data/DHF1K", list(range(1, 51)), 8, size=(192, 256))
base.items = base.items[::4]
data = Stage2Clips(base, "cache/s2_1-50_T8_s4")
n_val = max(1, len(data) // 5)
val = DataLoader(Subset(data, range(len(data) - n_val, len(data))), batch_size=2)

def load(ckpt):
    sp = SpatialSaliencyModel(pretrained=False)
    sp.load_state_dict(torch.load("docs/spatial_v1/weights/spatial_model_v1.pth", map_location="cpu", weights_only=True))
    m = TemporalSpatialModel(sp, hid_ch=64)
    if ckpt:
        m.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    return m.to(dev).eval()

variants = [("spatial only", None, "cuts", True),
            ("full", "checkpoints/s2_full_best.pt", "cuts", True),
            ("no_memory", "checkpoints/s2_nomem_best.pt", "all", True),
            ("no_temp_loss", "checkpoints/s2_nolam_best.pt", "cuts", True),
            ("no_flow", "checkpoints/s2_noflow_best.pt", "cuts", False),
            ("scalefree l1", "checkpoints/s2n_l1_best.pt", "cuts", True),
            ("scalefree l5", "checkpoints/s2n_l5_best.pt", "cuts", True),
            ("s2n no_memory", "checkpoints/s2n_nomem_best.pt", "all", True),
            ("s2n no_flow", "checkpoints/s2n_noflow_best.pt", "cuts", False),
            ("s2n no_loss", "checkpoints/s2n_nolam_best.pt", "cuts", True)]
gt_m = gt_s = 0.0
first = True
for name, ck, rmode, fon in variants:
    m = load(ck)
    a = dict(f=0.0, nf=0.0, mean=0.0, std=0.0, cc=0.0)
    n = 0
    with torch.no_grad():
        for batch in val:
            frames, gt = batch["frames"].to(dev), batch["gt"].to(dev)
            ff, fl, rs = batch["flows_feat"].to(dev), batch["flows_loss"].to(dev), batch["resets"].to(dev)
            mr = torch.ones_like(rs) if rmode == "all" else rs
            sal = m(frames, ff if fon else torch.zeros_like(ff), mr)
            b, t = sal.shape[:2]
            sf, gf = sal.flatten(0, 1), gt.flatten(0, 1)
            small = F.interpolate(sf, size=LOSS_HW, mode="bilinear", align_corners=False).view(b, t, 1, *LOSS_HW)
            a["f"] += sum(float(temporal_consistency_loss(small[:, k], small[:, k - 1], fl[:, k], rs[:, k])) for k in range(1, t)) / (t - 1)
            nsmall = small / (small.mean(dim=(2, 3, 4), keepdim=True) + 1e-6)
            a["nf"] += sum(float(temporal_consistency_loss(nsmall[:, k], nsmall[:, k - 1], fl[:, k], rs[:, k])) for k in range(1, t)) / (t - 1)
            a["mean"] += float(sf.mean())
            a["std"] += float(sf.flatten(1).std(dim=1).mean())
            a["cc"] += float(cc_metric(sf, gf).mean())
            if first:
                gt_m += float(gf.mean())
                gt_s += float(gf.flatten(1).std(dim=1).mean())
            n += 1
    if first:
        print(f"ground truth: mean {gt_m / n:.4f} contrast(std) {gt_s / n:.4f}")
        first = False
    f, mean = a["f"] / n, a["mean"] / n
    print(f"{name:13s} flicker {f:.5f} | mean {mean:.4f} std {a['std'] / n:.4f} | scale-free flicker {a['nf'] / n:.4f} | CC {a['cc'] / n:.3f}")
