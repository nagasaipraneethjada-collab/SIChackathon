import sys
sys.path.insert(0, ".")
import torch
from evaluation.temporal_metrics import mc_temporal_error

# a blob in the middle of the map
ys, xs = torch.meshgrid(torch.arange(32.), torch.arange(32.), indexing="ij")
prev = torch.exp(-((xs - 16) ** 2 + (ys - 16) ** 2) / 20).view(1, 1, 32, 32)

cur = torch.roll(prev, shifts=2, dims=3)             # blob moved 2 px to the right
flow_right = torch.zeros(1, 2, 32, 32); flow_right[:, 0] = -2   # current->previous
no_flow = torch.zeros(1, 2, 32, 32)

print("error with correct flow:", mc_temporal_error(cur, prev, flow_right).item())
print("error with zero flow   :", mc_temporal_error(cur, prev, no_flow).item())
cut = torch.tensor([True])
print("error on a scene cut (skipped):", mc_temporal_error(cur, prev, no_flow, cut).item())
