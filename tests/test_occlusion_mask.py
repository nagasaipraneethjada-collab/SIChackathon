import sys
sys.path.insert(0, ".")
import torch
from evaluation.temporal_metrics import mc_temporal_error

# a new object appears (occlusion): the previous frame cannot explain it
frame_prev = torch.zeros(1, 3, 32, 32)
frame_t = frame_prev.clone(); frame_t[:, :, 10:18, 10:18] = 1.0
pred_prev = torch.zeros(1, 1, 32, 32)
pred_t = torch.zeros(1, 1, 32, 32); pred_t[:, :, 10:18, 10:18] = 1.0
flow = torch.zeros(1, 2, 32, 32)

print("without occlusion mask:", mc_temporal_error(pred_t, pred_prev, flow).item(), "(expected 0.0625)")
print("with occlusion mask   :", mc_temporal_error(pred_t, pred_prev, flow, frame_t=frame_t, frame_prev=frame_prev).item(), "(expected 0.0)")
