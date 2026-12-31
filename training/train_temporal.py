import argparse
import os
import sys

sys.path.insert(0, ".")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from datasets.dhf1k import DHF1KClips
from models.fake_backbone import TinyDecoder
from models.mobilenet_backbone import MobileNetV3Backbone
from models.temporal_saliency import TemporalSaliencyModel
from models.mapwarp_saliency import MapWarpSaliencyModel
from motion.optical_flow import compute_flow, flow_to_tensor
from scene_detection.histogram_cut import SceneCutDetector
from training.temporal_loss import temporal_consistency_loss

FEAT_SIZE = 7     # backbone output size for a 224x224 input
ABLATION = {"reset": "cuts", "flow": "on", "mapwarp": "off"}
LOSS_SIZE = 56    # temporal loss runs at this size (cheaper to store and compute)


# ------------------------------------------------------------------ data
class DummyClipDataset(Dataset):
    """Stand-in for Person 1's DHF1K clips.
    Contract: __getitem__(i) returns (frames, gt)
      frames : uint8 numpy (T, H, W, 3), RGB
      gt     : float32 numpy (T, 1, H, W) in [0, 1]   (where people look)
    Here: a white square moving on a coloured background; odd clips have a cut in the middle."""

    def __init__(self, n_clips=16, T=8, size=224):
        self.n, self.T, self.size = n_clips, T, size

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = np.random.default_rng(idx)
        palette = [(60, 60, 200), (60, 200, 60), (200, 60, 60)]
        order = rng.permutation(3)
        cut = self.T // 2 if idx % 2 == 1 else None
        s = self.size
        ys, xs = np.mgrid[0:s, 0:s]
        starts = rng.integers(10, 100, size=2)
        speeds = rng.integers(3, 9, size=2)
        rows = rng.integers(40, s - 80, size=2)
        frames, gts = [], []
        for t in range(self.T):
            scene = 1 if (cut is not None and t >= cut) else 0
            tt = t - cut if scene == 1 else t
            frame = np.empty((s, s, 3), np.uint8)
            frame[:] = palette[order[scene]]
            x = int(starts[scene] + speeds[scene] * tt)
            y = int(rows[scene])
            frame[y:y + 40, x:x + 40] = 255
            cx, cy = x + 20, y + 20
            g = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * 20.0 ** 2)).astype(np.float32)
            frames.append(frame)
            gts.append(g[None])
        return np.stack(frames), np.stack(gts)


class FlowCachedDataset(Dataset):
    """Wraps any clip dataset with the contract above. Adds optical flow (computed ONCE and
    saved to disk) and scene-cut flags.
    NOTE: the cache is keyed by clip index, so the base dataset must return the same clip for
    the same index (no random crops or flips before this point)."""

    def __init__(self, base, cache_dir):
        self.base, self.cache_dir = base, cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def __len__(self):
        return len(self.base)

    def _compute(self, frames_rgb):
        bgr = np.ascontiguousarray(frames_rgb[..., ::-1])
        det = SceneCutDetector(threshold=0.5)
        resets, f_feat, f_loss = [], [], []
        for t in range(len(bgr)):
            resets.append(det.update(bgr[t]))
            h, w = bgr[t].shape[:2]
            flow = np.zeros((h, w, 2), np.float32) if t == 0 else compute_flow(bgr[t], bgr[t - 1])
            f_feat.append(flow_to_tensor(flow, FEAT_SIZE, FEAT_SIZE)[0].numpy())
            f_loss.append(flow_to_tensor(flow, LOSS_SIZE, LOSS_SIZE)[0].numpy())
        return (np.array(resets), np.stack(f_feat).astype(np.float16),
                np.stack(f_loss).astype(np.float16))

    def __getitem__(self, i):
        frames_rgb, gt = self.base[i]
        path = os.path.join(self.cache_dir, f"clip_{i}.npz")
        if os.path.exists(path):
            d = np.load(path)
            resets, f_feat, f_loss = d["resets"], d["feat"], d["loss"]
        else:
            resets, f_feat, f_loss = self._compute(frames_rgb)
            np.savez(path, resets=resets, feat=f_feat, loss=f_loss)
        return {
            "frames": torch.from_numpy(frames_rgb).permute(0, 3, 1, 2).float() / 255.0,
            "gt": torch.from_numpy(gt).float(),
            "flows_feat": torch.from_numpy(f_feat).float(),
            "flows_loss": torch.from_numpy(f_loss).float(),
            "resets": torch.from_numpy(resets).bool(),
        }


# ------------------------------------------------------------------ training
def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def step_losses(model, batch, device, lam):
    frames = batch["frames"].to(device)
    gt = batch["gt"].to(device)
    flows_feat = batch["flows_feat"].to(device)
    flows_loss = batch["flows_loss"].to(device)
    resets = batch["resets"].to(device)

    model_resets = resets
    if ABLATION["reset"] == "none":
        model_resets = torch.zeros_like(resets)
    elif ABLATION["reset"] == "all":
        model_resets = torch.ones_like(resets)
    model_flows = torch.zeros_like(flows_feat) if ABLATION["flow"] == "off" else flows_feat
    sal = (model(frames, model_flows, model_resets, torch.zeros_like(flows_loss) if ABLATION["flow"] == "off" else flows_loss) if ABLATION["mapwarp"] == "on" else model(frames, model_flows, model_resets))                    # (B, T, 1, H, W)
    b, t = sal.shape[:2]
    l_sal = F.binary_cross_entropy(sal, gt)                    # placeholder: swap for Person 1's loss

    small = F.interpolate(sal.flatten(0, 1), size=(LOSS_SIZE, LOSS_SIZE),
                          mode="bilinear", align_corners=False)
    small = small.view(b, t, 1, LOSS_SIZE, LOSS_SIZE)
    l_temp = 0
    for k in range(1, t):
        l_temp = l_temp + temporal_consistency_loss(small[:, k], small[:, k - 1],
                                                    flows_loss[:, k], resets[:, k])
    l_temp = l_temp / (t - 1)
    with torch.no_grad():
        pf = sal.flatten(0, 1).flatten(1)
        gf = gt.flatten(0, 1).flatten(1)
        pf = pf - pf.mean(1, keepdim=True)
        gf = gf - gf.mean(1, keepdim=True)
        cc = ((pf * gf).sum(1) / (pf.norm(dim=1) * gf.norm(dim=1) + 1e-8)).mean()
    return l_sal + lam * l_temp, l_sal, l_temp, cc


def run_epoch(model, loader, device, lam, opt=None, freeze_backbone=False):
    train = opt is not None
    model.train(train)
    if freeze_backbone:
        model.backbone.eval()
    sal_sum, temp_sum, cc_sum, n = 0.0, 0.0, 0.0, 0
    for batch in loader:
        with torch.set_grad_enabled(train):
            loss, l_sal, l_temp, cc = step_losses(model, batch, device, lam)
        if train:
            opt.zero_grad()
            loss.backward()
            opt.step()
        sal_sum += float(l_sal.detach())
        temp_sum += float(l_temp.detach())
        cc_sum += float(cc)
        n += 1
    return sal_sum / n, temp_sum / n, cc_sum / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--clips", type=int, default=16)
    parser.add_argument("--T", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lam", type=float, default=1.0, help="weight of the temporal loss")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--dhf1k", default=None, help="DHF1K root, e.g. data/DHF1K (default: dummy data)")
    parser.add_argument("--first-video", type=int, default=1)
    parser.add_argument("--last-video", type=int, default=5)
    parser.add_argument("--clip-step", type=int, default=1, help="use every k-th clip (faster CPU tests)")
    parser.add_argument("--reset-mode", default="cuts", choices=["cuts", "none", "all"],
                        help="ablation: when the memory is cleared (all = no memory at all)")
    parser.add_argument("--flow", default="on", choices=["on", "off"],
                        help="ablation: warp the memory with optical flow")
    parser.add_argument("--tag", default="temporal", help="name for the saved checkpoint")
    parser.add_argument("--map-warp", default="off", choices=["on", "off"], help="decoder at 56x56 sees the flow-warped previous map")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    ABLATION["reset"], ABLATION["flow"] = args.reset_mode, args.flow
    ABLATION["mapwarp"] = args.map_warp
    torch.manual_seed(args.seed)
    device = pick_device()
    print("device:", device)

    # TODO: replace DummyClipDataset with Person 1's DHF1K clip dataset (same contract)
    if args.dhf1k:
        ids = list(range(args.first_video, args.last_video + 1))
        base = DHF1KClips(args.dhf1k, ids, args.T)
        base.items = base.items[::args.clip_step]
        default_cache = f"cache/dhf1k_{args.first_video}-{args.last_video}_T{args.T}_s{args.clip_step}"
    else:
        base = DummyClipDataset(args.clips, args.T)
        default_cache = f"cache/dummy_T{args.T}"
    data = FlowCachedDataset(base, args.cache_dir or default_cache)
    n_val = max(1, len(data) // 5)
    train_set = Subset(data, range(0, len(data) - n_val))
    val_set = Subset(data, range(len(data) - n_val, len(data)))
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = TemporalSaliencyModel(MobileNetV3Backbone(pretrained=True), TinyDecoder(32),
                                  feat_ch=576, hid_ch=32).to(device)
    if args.map_warp == "on":
        model = MapWarpSaliencyModel(MobileNetV3Backbone(pretrained=True), feat_ch=576, hid_ch=32).to(device)
    if args.freeze_backbone:
        for prm in model.backbone.parameters():
            prm.requires_grad = False
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr)

    os.makedirs("checkpoints", exist_ok=True)
    best = float("inf")
    for ep in range(1, args.epochs + 1):
        tr_sal, tr_temp, tr_cc = run_epoch(model, train_loader, device, args.lam, opt, args.freeze_backbone)
        va_sal, va_temp, va_cc = run_epoch(model, val_loader, device, args.lam, None, args.freeze_backbone)
        score = va_sal + args.lam * va_temp
        flag = ""
        if score < best:
            best = score
            best_info = (ep, va_sal, va_temp, va_cc)
            torch.save({"model": model.state_dict(), "epoch": ep, "val": score},
                       f"checkpoints/{args.tag}_best.pt")
            flag = "  <- saved"
        print(f"epoch {ep} | train sal {tr_sal:.4f} temp {tr_temp:.5f} | "
              f"val sal {va_sal:.4f} temp {va_temp:.5f} CC {va_cc:.3f}{flag}")

    print(f"BEST epoch {best_info[0]}: val sal {best_info[1]:.4f} temp {best_info[2]:.5f} CC {best_info[3]:.3f}  [{args.tag}]")


if __name__ == "__main__":
    main()
