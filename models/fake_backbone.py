import torch.nn as nn
import torch.nn.functional as F


class TinyBackbone(nn.Module):
    """Stand-in for Person 1's MobileNetV3-Small. (N,3,224,224) -> (N,out_ch,7,7)."""

    def __init__(self, out_ch=64):
        super().__init__()
        layers, ch = [], 3
        for c in [8, 16, 32, 48, out_ch]:          # 5 stride-2 convs = /32
            layers += [nn.Conv2d(ch, c, 3, stride=2, padding=1), nn.ReLU()]
            ch = c
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TinyDecoder(nn.Module):
    """Stand-in for Person 1's decoder. (N,C,h,w) -> (N,1,H,W) in [0,1]."""

    def __init__(self, in_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 1, 1)

    def forward(self, x, out_size):
        x = F.relu(self.conv1(x))
        x = self.conv2(x)
        x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return torch_sigmoid(x)


def torch_sigmoid(x):
    import torch
    return torch.sigmoid(x)
