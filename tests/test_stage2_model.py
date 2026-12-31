import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from models.spatial_model import SpatialSaliencyModel
from models.temporal_spatial import TemporalSpatialModel

sp = SpatialSaliencyModel(pretrained=False)
sp.load_state_dict(torch.load("docs/spatial_v1/weights/spatial_model_v1.pth",
                              map_location="cpu", weights_only=True), strict=True)
m = TemporalSpatialModel(sp, hid_ch=64)
m.train()
print("spatial part still in eval mode:", (not sp.training) and (not sp.decoder.training))

frames = torch.rand(1, 6, 3, 192, 256)
flows = torch.zeros(1, 6, 2, 6, 8)
resets = torch.zeros(1, 6, dtype=torch.bool)
m.eval()
with torch.no_grad():
    out = m(frames, flows, resets)
    ref = torch.stack([sp((frames[:, t] - m.mean) / m.std) for t in range(6)], dim=1)
print("output shape:", tuple(out.shape))
print("max difference from spatial model at init (expect 0):", float((out - ref).abs().max()))

torch.nn.init.normal_(m.proj_out.weight, std=0.01)
m.train()
m(frames, flows, resets).mean().backward()
g = sum(float(p.grad.abs().sum()) for p in m.gru.parameters() if p.grad is not None)
print("gradient reaches the ConvGRU:", g > 0)
print("spatial params that got gradients (expect 0):", sum(p.grad is not None for p in sp.parameters()))
print("trainable params:", sum(p.numel() for p in m.parameters() if p.requires_grad))
