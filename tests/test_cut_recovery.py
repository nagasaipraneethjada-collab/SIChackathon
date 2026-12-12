import sys
sys.path.insert(0, ".")
import torch
from evaluation.cut_recovery import cut_recovery_time

torch.manual_seed(0)
alone = torch.rand(20, 1, 16, 16)                                  # shot B alone
stitched = torch.cat([torch.rand(10, 1, 16, 16), alone.clone()])   # shot A, then shot B
cut = 10

for m in (0, 2, 4):          # pretend the old shot leaks for m frames after the cut
    s = stitched.clone()
    s[cut:cut + m] += 0.3
    print(f"leak for {m} frames -> recovery time:", cut_recovery_time(s, alone, cut), f"(expected {m})")

s = stitched.clone(); s[cut:] += 0.3
print("never recovers      -> recovery time:", cut_recovery_time(s, alone, cut), "(expected None)")
