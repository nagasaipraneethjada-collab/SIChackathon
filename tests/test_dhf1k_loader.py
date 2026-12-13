import sys
sys.path.insert(0, ".")
import cv2
import numpy as np
from datasets.dhf1k import DHF1KClips

ds = DHF1KClips("data/DHF1K", [1, 2, 3, 4, 5], T=8)
print("usable frames per video:", ds.frame_counts)
print("number of clips:", len(ds))

frames, gt = ds[0]
print("frames:", frames.shape, frames.dtype, " gt:", gt.shape, gt.dtype)
print("gt range:", float(gt.min()), "-", float(gt.max()), " mean:", float(gt.mean()))

vid, start = ds.items[1]
cap = cv2.VideoCapture(ds._video_path(vid))
seq = []
for _ in range(start + ds.T):
    ok, f = cap.read()
    seq.append(cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA)[..., ::-1])
cap.release()
f1, _ = ds[1]
diff = np.abs(f1.astype(float) - np.stack(seq[start:start + ds.T]).astype(float)).mean()
print("seek check, mean abs pixel difference (should be ~0):", round(float(diff), 3))

tiles = []
for t in (0, 4, 7):
    bgr = np.ascontiguousarray(frames[t][..., ::-1])
    heat = cv2.applyColorMap((gt[t, 0] * 255).astype(np.uint8), cv2.COLORMAP_JET)
    tiles.append(cv2.addWeighted(bgr, 0.6, heat, 0.4, 0))
cv2.imwrite("results/dhf1k_check.png", cv2.hconcat(tiles))
print("saved results/dhf1k_check.png")
