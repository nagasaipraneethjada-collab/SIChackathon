import argparse
import os
import sys

sys.path.insert(0, ".")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from datasets.dhf1k import DHF1KClips
from evaluation.saliency_metrics import cc_metric
from models.spatial_model import SpatialSaliencyModel
from models.temporal_spatial import TemporalSpatialModel
from training.losses import SaliencyLoss
from training.stage2_data import LOSS_HW, Stage2Clips
from training.temporal_loss import temporal_consistency_loss

SIZE = (192, 256)
WEIGHTS = "docs/spatial_v1/weights/spatial_model_v1.pth"


def step(model, crit, batch, dev, lam, reset_mode, flow_on):
    frames = batch["frames"].to(dev)
    gt = batch["gt"].to(dev)
    ff = batch["flows_feat"].to(dev)
    fl = batch["flows_loss"].to(dev)
    rs = batch["resets"].to(dev)
    mr = rs
    if reset_mode == "none":
        mr = torch.zeros_like(rs)
    elif reset_mode == "all":
        mr = torch.ones_like(rs)
    mf = ff if flow_on else torch.zeros_like(ff)
    sal = model(frames, mf, mr)                                   # (B,T,1,192,256)
    b, t = sal.shape[:2]
    sf, gf = sal.flatten(0, 1), gt.flatten(0, 1)
    l_sal, _ = crit(sf, gf)                                       # Person 1's KL + CC + MSE
    small = F.interpolate(sf, size=LOSS_HW, mode="bilinear", align_corners=False)
    small = small.view(b, t, 1, *LOSS_HW)
    small = small / (small.mean(dim=(2, 3, 4), keepdim=True) + 1e-6)   # scale-free: dimming no longer lowers the loss
    l_temp = 0
    for k in range(1, t):
        l_temp = l_temp + temporal_consistency_loss(small[:, k], small[:, k - 1], fl[:, k], rs[:, k])
    l_temp = l_temp / (t - 1)
    with torch.no_grad():
        cc = cc_metric(sf, gf).mean()
    return l_sal + lam * l_temp, l_sal, l_temp, cc


def run_epoch(model, crit, loader, dev, lam, opt, reset_mode, flow_on):
    train = opt is not None
    model.train(train)
    sums, n = [0.0, 0.0, 0.0], 0
    for batch in loader:
        with torch.set_grad_enabled(train):
            loss, l_sal, l_temp, cc = step(model, crit, batch, dev, lam, reset_mode, flow_on)
        if train:
            opt.zero_grad()
            loss.backward()
            opt.step()
        sums[0] += float(l_sal.detach())
        sums[1] += float(l_temp.detach())
        sums[2] += float(cc)
        n += 1
    return [s / n for s in sums]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dhf1k", default="data/DHF1K")
    ap.add_argument("--first-video", type=int, default=1)
    ap.add_argument("--last-video", type=int, default=50)
    ap.add_argument("--clip-step", type=int, default=4)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=10.0, help="weight of the temporal loss")
    ap.add_argument("--hid", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reset-mode", default="cuts", choices=["cuts", "none", "all"])
    ap.add_argument("--flow", default="on", choices=["on", "off"])
    ap.add_argument("--tag", default="s2")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)

    ids = list(range(a.first_video, a.last_video + 1))
    base = DHF1KClips(a.dhf1k, ids, a.T, size=SIZE)
    base.items = base.items[::a.clip_step]
    data = Stage2Clips(base, f"cache/s2_{a.first_video}-{a.last_video}_T{a.T}_s{a.clip_step}")
    for i in tqdm(range(len(data)), desc="caching flow"):
        data[i]
    n_val = max(1, len(data) // 5)
    tr = DataLoader(Subset(data, range(0, len(data) - n_val)), batch_size=a.batch_size, shuffle=True)
    va = DataLoader(Subset(data, range(len(data) - n_val, len(data))), batch_size=a.batch_size)

    sp = SpatialSaliencyModel(pretrained=False)
    sp.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    model = TemporalSpatialModel(sp, hid_ch=a.hid).to(dev)
    crit = SaliencyLoss()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    flow_on = a.flow == "on"

    s0 = run_epoch(model, crit, va, dev, a.lam, None, a.reset_mode, flow_on)
    print(f"epoch 0 (= spatial model only, no training) | val sal {s0[0]:.4f} temp {s0[1]:.5f} CC {s0[2]:.3f}")

    os.makedirs("checkpoints", exist_ok=True)
    best = float("inf")
    for ep in range(1, a.epochs + 1):
        t_ = run_epoch(model, crit, tr, dev, a.lam, opt, a.reset_mode, flow_on)
        v_ = run_epoch(model, crit, va, dev, a.lam, None, a.reset_mode, flow_on)
        score = v_[0] + a.lam * v_[1]
        flag = ""
        if score < best:
            best = score
            torch.save({"model": model.state_dict(), "epoch": ep, "val": score}, f"checkpoints/{a.tag}_best.pt")
            flag = "  <- saved"
        print(f"epoch {ep} | train sal {t_[0]:.4f} temp {t_[1]:.5f} | "
              f"val sal {v_[0]:.4f} temp {v_[1]:.5f} CC {v_[2]:.3f}{flag}")


if __name__ == "__main__":
    main()
