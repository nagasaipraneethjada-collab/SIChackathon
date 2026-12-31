import sys
sys.path.insert(0, ".")
import cv2
import numpy as np
import torch

from motion.optical_flow import compute_flow, flow_to_tensor
from scene_detection.histogram_cut import SceneCutDetector
from models.mobilenet_backbone import MobileNetV3Backbone
from models.fake_backbone import TinyDecoder
from models.temporal_saliency import TemporalSaliencyModel
from training.temporal_loss import temporal_consistency_loss

cap = cv2.VideoCapture(sys.argv[1])
frames = []
while len(frames) < 75:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(cv2.resize(f, (224, 224)))
frames = frames[45:75]                   # 30 frames, the cut at 60 is at index 15
T = len(frames)

detector = SceneCutDetector(threshold=0.5)
resets, flows_full, flows_feat = [], [], []
for i, f in enumerate(frames):
    resets.append(detector.update(f))
    flow = np.zeros((224, 224, 2), np.float32) if i == 0 else compute_flow(f, frames[i - 1])
    flows_full.append(flow_to_tensor(flow, 224, 224)[0])
    flows_feat.append(flow_to_tensor(flow, 7, 7)[0])

x = torch.from_numpy(np.stack(frames)[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255.0
x = x.unsqueeze(0)
flows_full = torch.stack(flows_full).unsqueeze(0)
flows_feat = torch.stack(flows_feat).unsqueeze(0)
resets = torch.tensor(resets).unsqueeze(0)
print("cuts flagged at:", resets[0].nonzero().flatten().tolist(), "(expected [15])")

model = TemporalSaliencyModel(MobileNetV3Backbone(pretrained=True), TinyDecoder(32),
                              feat_ch=576, hid_ch=32)
sal = model(x, flows_feat, resets)
print("saliency shape:", tuple(sal.shape))

loss = 0
for t in range(1, T):
    loss = loss + temporal_consistency_loss(sal[:, t], sal[:, t - 1], flows_full[:, t], resets[:, t])
loss = loss / (T - 1)
loss.backward()
ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
print("temporal loss:", float(loss.detach()))
print("gradients finite everywhere:", ok)

n_back = sum(p.numel() for p in model.backbone.parameters())
n_gru = sum(p.numel() for p in model.gru.parameters())
n_all = sum(p.numel() for p in model.parameters())
print(f"params  backbone: {n_back:,}   ConvGRU: {n_gru:,}   total: {n_all:,}")
print(f"size    ConvGRU: {n_gru * 4 / 1e6:.2f} MB   total (fp32): {n_all * 4 / 1e6:.2f} MB   (target <= 16 MB)")
