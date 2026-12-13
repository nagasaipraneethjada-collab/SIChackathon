
import torch
import torch.nn as nn

from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)


class SpatialEncoder(nn.Module):

    def __init__(self, pretrained=True):

        super().__init__()

        weights = (
            MobileNet_V3_Small_Weights.DEFAULT
            if pretrained
            else None
        )

        backbone = mobilenet_v3_small(
            weights=weights
        )

        # Retain only feature extraction layers
        self.features = backbone.features

        self.out_channels = 576
        self.output_stride = 32

    def forward(self, x):

        features = self.features(x)

        return features

    def freeze(self):

        for parameter in self.features.parameters():
            parameter.requires_grad = False

    def unfreeze(self):

        for parameter in self.features.parameters():
            parameter.requires_grad = True
