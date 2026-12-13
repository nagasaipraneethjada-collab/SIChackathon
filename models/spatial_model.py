
import torch.nn as nn

from models.spatial import SpatialEncoder
from models.decoder import SpatialDecoder


class SpatialSaliencyModel(nn.Module):

    def __init__(self, pretrained=True):

        super().__init__()

        self.encoder = SpatialEncoder(
            pretrained=pretrained
        )

        self.decoder = SpatialDecoder(
            in_channels=self.encoder.out_channels
        )

    def encode(self, images):

        return self.encoder(images)

    def decode(self, features, output_size=(192, 256)):

        return self.decoder(
            features,
            output_size=output_size
        )

    def forward(self, images):

        output_size = images.shape[-2:]

        features = self.encode(images)

        saliency = self.decode(
            features,
            output_size=output_size
        )

        return saliency

    def freeze_encoder(self):

        self.encoder.freeze()

    def unfreeze_encoder(self):

        self.encoder.unfreeze()
