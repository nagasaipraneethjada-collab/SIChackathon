import sys
sys.path.insert(0, ".")
from tqdm import tqdm
from datasets.dhf1k import DHF1KClips
from training.train_temporal import FlowCachedDataset

first, last, T, step = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
base = DHF1KClips("data/DHF1K", list(range(first, last + 1)), T)
base.items = base.items[::step]
data = FlowCachedDataset(base, f"cache/dhf1k_{first}-{last}_T{T}_s{step}")
for i in tqdm(range(len(data)), desc="caching flow"):
    data[i]
print("done:", len(data), "clips cached")
