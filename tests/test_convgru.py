import sys
sys.path.insert(0, ".")
import torch
from models.convgru import MotionConvGRU

torch.manual_seed(0)
m = MotionConvGRU(16, 16).eval()

x1 = torch.randn(1, 6, 16, 14, 14)
x2 = x1.clone()
x2[:, :3] = torch.randn(1, 3, 16, 14, 14)      # different history before frame 3
flows = torch.zeros(1, 6, 2, 14, 14)

cut = torch.zeros(1, 6, dtype=torch.bool); cut[:, 3] = True
none = torch.zeros(1, 6, dtype=torch.bool)

with torch.no_grad():
    a1, a2 = m(x1, flows, cut), m(x2, flows, cut)
    b1, b2 = m(x1, flows, none), m(x2, flows, none)

print("output shape:", tuple(a1.shape))
print("before the cut the histories differ        :", not torch.allclose(a1[:, :3], a2[:, :3]))
print("WITH reset, frames 3+ ignore old scene     :", torch.allclose(a1[:, 3:], a2[:, 3:], atol=1e-6))
print("WITHOUT reset, old scene leaks into frames 3+:", not torch.allclose(b1[:, 3:], b2[:, 3:]))
