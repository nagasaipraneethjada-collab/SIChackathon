import torch.nn as nn

from models.convgru import MotionConvGRU


class TemporalSaliencyModel(nn.Module):
    """frames (B,T,3,H,W) + flows at feature size (B,T,2,h,w) + resets (B,T)
    -> saliency maps (B,T,1,H,W)."""

    def __init__(self, backbone, decoder, feat_ch, hid_ch=32):
        super().__init__()
        self.backbone = backbone
        self.gru = MotionConvGRU(feat_ch, hid_ch)
        self.decoder = decoder

    def forward(self, frames, flows_feat, resets):
        b, t, c, h, w = frames.shape
        f = self.backbone(frames.flatten(0, 1))            # per-frame features
        f = f.view(b, t, *f.shape[1:])
        hid = self.gru(f, flows_feat, resets)              # temporal part (yours)
        sal = self.decoder(hid.flatten(0, 1), (h, w))
        return sal.view(b, t, 1, h, w)
