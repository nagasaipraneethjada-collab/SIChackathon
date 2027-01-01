import sys, time
sys.path.insert(0, ".")
import numpy as np, torch
from models.spatial_model import SpatialSaliencyModel
from models.temporal_spatial import TemporalSpatialModel
from motion.optical_flow import compute_flow

sp = SpatialSaliencyModel(pretrained=False)
sp.load_state_dict(torch.load("docs/spatial_v1/weights/spatial_model_v1.pth", map_location="cpu", weights_only=True))
m = TemporalSpatialModel(sp, hid_ch=64)
m.load_state_dict(torch.load("docs/temporal_v2/weights/temporal_spatial_v2_seed0.pth", map_location="cpu")["model"])
m.eval()
n = sum(p.numel() for p in m.parameters())
print(f"parameters: {n:,} | fp32 {n * 4 / 1e6:.2f} MB | fp16 {n * 2 / 1e6:.2f} MB")

def bench(dev, runs=60):
    mm = m.to(dev)
    x = torch.rand(1, 1, 3, 192, 256, device=dev)
    f = torch.zeros(1, 1, 2, 6, 8, device=dev)
    r = torch.zeros(1, 1, dtype=torch.bool, device=dev)
    ts = []
    with torch.no_grad():
        for _ in range(10):
            mm(x, f, r)
        for _ in range(runs):
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            mm(x, f, r)
            if dev == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))

cpu_ms = bench("cpu")
gpu_ms = bench("cuda") if torch.cuda.is_available() else float("nan")
a = np.random.randint(0, 255, (192, 256, 3), np.uint8)
b = np.random.randint(0, 255, (192, 256, 3), np.uint8)
ft = []
for _ in range(30):
    t0 = time.perf_counter()
    compute_flow(a, b)
    ft.append((time.perf_counter() - t0) * 1000)
flow_ms = float(np.median(ft))
print(f"model, one frame: CPU {cpu_ms:.1f} ms | GPU {gpu_ms:.1f} ms")
print(f"optical flow (Farneback, CPU): {flow_ms:.1f} ms")
print(f"whole pipeline on this laptop's CPU: {cpu_ms + flow_ms:.1f} ms per frame = {1000 / (cpu_ms + flow_ms):.0f} FPS")
print("Note: laptop, not a phone; flow runs outside the model, as in the proposal.")
