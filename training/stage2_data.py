import os
import numpy as np
import torch
from torch.utils.data import Dataset
from motion.optical_flow import compute_flow, flow_to_tensor
from scene_detection.histogram_cut import SceneCutDetector

FEAT_HW = (6, 8)      # her encoder output size for a 192x256 input
LOSS_HW = (48, 64)    # temporal loss is computed at this size


class Stage2Clips(Dataset):
    """Wraps DHF1KClips (192x256). Adds optical flow (computed once, cached) and scene-cut flags."""

    def __init__(self, base, cache_dir):
        self.base, self.cache_dir = base, cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def __len__(self):
        return len(self.base)

    def _compute(self, frames_rgb):
        bgr = np.ascontiguousarray(frames_rgb[..., ::-1])
        det = SceneCutDetector(threshold=0.5)
        resets, ff, fl = [], [], []
        for t in range(len(bgr)):
            resets.append(det.update(bgr[t]))
            h, w = bgr[t].shape[:2]
            flow = np.zeros((h, w, 2), np.float32) if t == 0 else compute_flow(bgr[t], bgr[t - 1])
            ff.append(flow_to_tensor(flow, *FEAT_HW)[0].numpy())
            fl.append(flow_to_tensor(flow, *LOSS_HW)[0].numpy())
        return (np.array(resets), np.stack(ff).astype(np.float16), np.stack(fl).astype(np.float16))

    def __getitem__(self, i):
        frames_rgb, gt = self.base[i]
        path = os.path.join(self.cache_dir, f"clip_{i}.npz")
        if os.path.exists(path):
            d = np.load(path)
            resets, ff, fl = d["resets"], d["feat"], d["loss"]
        else:
            resets, ff, fl = self._compute(frames_rgb)
            np.savez(path, resets=resets, feat=ff, loss=fl)
        return {
            "frames": torch.from_numpy(frames_rgb).permute(0, 3, 1, 2).float() / 255.0,
            "gt": torch.from_numpy(gt).float(),
            "flows_feat": torch.from_numpy(ff).float(),
            "flows_loss": torch.from_numpy(fl).float(),
            "resets": torch.from_numpy(resets).bool(),
        }
