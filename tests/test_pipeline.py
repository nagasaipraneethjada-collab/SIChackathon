import sys
sys.path.insert(0, ".")
import cv2
import numpy as np
import torch

from motion.optical_flow import compute_flow, flow_to_tensor
from scene_detection.histogram_cut import SceneCutDetector
from models.fake_backbone import TinyBackbone, TinyDecoder
from models.temporal_saliency import TemporalSaliencyModel
from training.temporal_loss import temporal_consistency_loss
from evaluation.temporal_metrics import mc_temporal_error

T = 90                                   # frames 0..89 (includes the cut at 60)
cap = cv2.VideoCapture(sys.argv[1])
frames = []
while len(frames) < T:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(cv2.resize(f, (224, 224)))
T = len(frames)

detector = SceneCutDetector(threshold=0.5)
resets, flows_full, flows_feat = [], [], []
for i, f in enumerate(frames):
    resets.append(detector.update(f))
    if i == 0:
        flow = np.zeros((224, 224, 2), np.float32)
    else:
        flow = compute_flow(f, frames[i - 1])            # current -> previous
    flows_full.append(flow_to_tensor(flow, 224, 224)[0])
    flows_feat.append(flow_to_tensor(flow, 7, 7)[0])

x = torch.from_numpy(np.stack(frames)[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255.0
x = x.unsqueeze(0)                                        # (1,T,3,224,224)
flows_full = torch.stack(flows_full).unsqueeze(0)         # (1,T,2,224,224)
flows_feat = torch.stack(flows_feat).unsqueeze(0)         # (1,T,2,7,7)
resets = torch.tensor(resets).unsqueeze(0)                # (1,T)
print("cuts flagged at:", resets[0].nonzero().flatten().tolist())

model = TemporalSaliencyModel(TinyBackbone(64), TinyDecoder(32), feat_ch=64, hid_ch=32)
sal = model(x, flows_feat, resets)
print("saliency shape:", tuple(sal.shape), " range:", float(sal.min()), "-", float(sal.max()))

loss = 0
errs = []
for t in range(1, T):
    loss = loss + temporal_consistency_loss(sal[:, t], sal[:, t - 1], flows_full[:, t], resets[:, t])
    errs.append(float(mc_temporal_error(sal[:, t], sal[:, t - 1], flows_full[:, t], resets[:, t])))
loss = loss / (T - 1)
loss.backward()
ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
print("temporal loss:", float(loss))
print("gradients flow through backbone + GRU + decoder:", ok)
print("mean MC temporal error (untrained model):", sum(errs) / len(errs))
