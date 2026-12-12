import torch
import torch.nn as nn

from motion.optical_flow import warp


class ConvGRUCell(nn.Module):
    """One ConvGRU step: x (B, in_ch, H, W), h (B, hid_ch, H, W) -> new h."""

    def __init__(self, in_ch, hid_ch, k=3):
        super().__init__()
        pad = k // 2
        self.gates = nn.Conv2d(in_ch + hid_ch, 2 * hid_ch, k, padding=pad)
        self.cand = nn.Conv2d(in_ch + hid_ch, hid_ch, k, padding=pad)

    def forward(self, x, h):
        z, r = torch.sigmoid(self.gates(torch.cat([x, h], dim=1))).chunk(2, dim=1)
        n = torch.tanh(self.cand(torch.cat([x, r * h], dim=1)))
        return (1 - z) * h + z * n


class MotionConvGRU(nn.Module):
    """Motion-compensated ConvGRU with scene-cut reset.

    feats  : (B, T, C, H, W)  spatial features from Person 1's backbone
    flows  : (B, T, 2, H, W)  flow current->previous, in feature-map pixels
                              (flow[:, 0] is all zeros, it has no previous frame)
    resets : (B, T) bool      True = this frame starts a new scene
    returns: (B, T, hid_ch, H, W)
    """

    def __init__(self, in_ch, hid_ch, k=3):
        super().__init__()
        self.hid_ch = hid_ch
        self.cell = ConvGRUCell(in_ch, hid_ch, k)

    def step(self, x, h_prev, flow, reset):
        b, _, hh, ww = x.shape
        if h_prev is None:
            h = x.new_zeros(b, self.hid_ch, hh, ww)
        else:
            h = warp(h_prev, flow)                       # follow the motion
        keep = (~reset).to(x.dtype).view(b, 1, 1, 1)     # 0 where a cut happened
        h = h * keep                                     # forget the old scene
        return self.cell(x, h)

    def forward(self, feats, flows, resets):
        h = None
        outs = []
        for t in range(feats.shape[1]):
            h = self.step(feats[:, t], h, flows[:, t], resets[:, t])
            outs.append(h)
        return torch.stack(outs, dim=1)
