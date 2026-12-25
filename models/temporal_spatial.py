import torch
import torch.nn as nn
from models.convgru import MotionConvGRU


class TemporalSpatialModel(nn.Module):
    """Person 1's spatial model (frozen) + our motion ConvGRU between her encoder and decoder.
    proj_out starts at zero, so at initialisation the output equals the spatial model exactly."""

    def __init__(self, spatial, hid_ch=64):
        super().__init__()
        self.spatial = spatial
        c = spatial.encoder.out_channels
        self.proj_in = nn.Sequential(nn.Conv2d(c, hid_ch, 1), nn.ReLU(inplace=True))
        self.gru = MotionConvGRU(hid_ch, hid_ch)
        self.proj_out = nn.Conv2d(hid_ch, c, 1)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)
        for p in self.spatial.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.spatial.eval()          # frozen part keeps BatchNorm in eval mode
        return self

    def forward(self, frames, flows_feat, resets):
        # frames (B,T,3,H,W) in [0,1] RGB; flows_feat (B,T,2,6,8) current->previous; resets (B,T) bool
        b, t, _, h, w = frames.shape
        x = (frames.flatten(0, 1) - self.mean) / self.std
        with torch.no_grad():
            f = self.spatial.encode(x)                              # (B*T, 576, 6, 8)
        fh, fw = f.shape[-2:]
        z = self.proj_in(f).view(b, t, -1, fh, fw)
        hid = self.gru(z, flows_feat, resets)                       # (B,T,hid,6,8)
        corr = self.proj_out(hid.flatten(0, 1))
        sal = self.spatial.decode(f + corr, output_size=(h, w))
        return sal.view(b, t, 1, h, w)
