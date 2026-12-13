
import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            # Depthwise convolution
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                groups=in_channels,
                bias=False
            ),

            nn.BatchNorm2d(in_channels),

            nn.ReLU(inplace=True),

            # Pointwise convolution
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.block(x)


class DecoderBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.conv = DepthwiseSeparableConv(
            in_channels,
            out_channels
        )

    def forward(self, x):

        x = F.interpolate(
            x,
            scale_factor=2,
            mode="bilinear",
            align_corners=False
        )

        x = self.conv(x)

        return x


class SpatialDecoder(nn.Module):

    def __init__(self, in_channels=576):

        super().__init__()

        # Reduce encoder channels
        self.projection = nn.Sequential(

            nn.Conv2d(
                in_channels,
                128,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(128),

            nn.ReLU(inplace=True)
        )

        # Progressive spatial reconstruction
        self.block1 = DecoderBlock(128, 64)

        self.block2 = DecoderBlock(64, 32)

        self.block3 = DecoderBlock(32, 16)

        # Single-channel prediction
        self.prediction_head = nn.Conv2d(
            16,
            1,
            kernel_size=1
        )

    def forward(self, features, output_size=(192, 256)):

        x = self.projection(features)

        x = self.block1(x)

        x = self.block2(x)

        x = self.block3(x)

        x = self.prediction_head(x)

        x = F.interpolate(
            x,
            size=output_size,
            mode="bilinear",
            align_corners=False
        )

        saliency = torch.sigmoid(x)

        return saliency
