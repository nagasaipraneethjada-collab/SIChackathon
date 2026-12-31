import sys
sys.path.insert(0, ".")
import numpy as np
from datasets.dhf1k import DHF1KClips


def cc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum()) * np.sqrt((b * b).sum()) + 1e-8))


ds = DHF1KClips("data/DHF1K", list(range(1, 51)), T=8)
ds.items = ds.items[::4]
n_val = max(1, len(ds.items) // 5)
train_items, val_items = ds.items[:-n_val], ds.items[-n_val:]


def maps(items, every=1):
    for vid, s in items:
        for t in range(0, ds.T, every):
            yield ds._read_map(vid, s + t + 1)[0]


mean_map = np.mean([m for m in maps(train_items, every=4)], axis=0)
H = W = ds.size
ys, xs = np.mgrid[0:H, 0:W]
center = np.exp(-(((xs - W / 2) / (0.25 * W)) ** 2 + ((ys - H / 2) / (0.25 * H)) ** 2) / 2)

print("validation clips:", len(val_items))
print("CC of a fixed centre blob            :", round(np.mean([cc(center, m) for m in maps(val_items)]), 3))
print("CC of the average training saliency  :", round(np.mean([cc(mean_map, m) for m in maps(val_items)]), 3))
