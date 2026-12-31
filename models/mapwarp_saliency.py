import torch
import torch.nn as nn
import torch.nn.functional as F
from models.convgru import MotionConvGRU
from motion.optical_flow import warp


class MapWarpSaliencyModel(nn.Module):
    """Backbone -> ConvGRU (7x7) -> decoder at 56x56 that also sees the previous saliency
    map warped to the current frame with optical flow (zeroed at scene cuts)."""

    def __init__(self, backbone, feat_ch, hid_ch=32, map_size=56):
        super().__init__()
        self.backbone = backbone
        self.gru = MotionConvGRU(feat_ch, hid_ch)
        self.map_size = map_size
        self.head = nn.Sequential(
            nn.Conv2d(hid_ch + 1, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1))

    def forward(self, frames, flows_feat, resets, flows_map):
        b, t, c, h, w = frames.shape
        f = self.backbone(frames.flatten(0, 1))
        f = f.view(b, t, *f.shape[1:])
        hid = self.gru(f, flows_feat, resets)                 # (B, T, hid, 7, 7)
        m = self.map_size
        prev = torch.zeros(b, 1, m, m, device=frames.device, dtype=frames.dtype)
        outs = []
        for k in range(t):
            if k == 0:
                warped = torch.zeros_like(prev)
            else:
                warped = warp(prev, flows_map[:, k])
                warped = warped * (~resets[:, k]).float().view(b, 1, 1, 1)
            hk = F.interpolate(hid[:, k], size=(m, m), mode="bilinear", align_corners=False)
            cur = torch.sigmoid(self.head(torch.cat([hk, warped], dim=1)))
            outs.append(cur)
            prev = cur
        sal = torch.stack(outs, dim=1)                        # (B, T, 1, 56, 56)
        sal = F.interpolate(sal.flatten(0, 1), size=(h, w), mode="bilinear", align_corners=False)
        return sal.view(b, t, 1, h, w)
