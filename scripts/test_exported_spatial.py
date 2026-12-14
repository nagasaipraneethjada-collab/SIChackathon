import sys
import json
import hashlib
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.spatial import SpatialEncoder
from models.decoder import SpatialDecoder
from models.spatial_model import SpatialSaliencyModel


WEIGHTS_DIR = ROOT / "docs/spatial_v1/weights"


@torch.inference_mode()
def main():

    torch.manual_seed(42)

    device = torch.device("cpu")

    print("=" * 65)
    print("PORTABLE SPATIAL MODEL INTEGRATION TEST")
    print("=" * 65)

    # Verify exported weight integrity

    with open(
        WEIGHTS_DIR / "model_metadata.json"
    ) as file:
        metadata = json.load(file)

    for filename, details in metadata["files"].items():

        path = WEIGHTS_DIR / filename

        checksum = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        assert checksum == details["sha256"]

        print(f"{filename}: CHECKSUM PASS")

    # Load complete spatial model

    model = SpatialSaliencyModel(
        pretrained=False
    ).to(device)

    model.load_state_dict(
        torch.load(
            WEIGHTS_DIR / "spatial_model_v1.pth",
            map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    model.eval()

    # Load encoder independently

    encoder = SpatialEncoder(
        pretrained=False
    ).to(device)

    encoder.load_state_dict(
        torch.load(
            WEIGHTS_DIR / "spatial_encoder_v1.pth",
            map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    encoder.eval()

    # Load decoder independently

    decoder = SpatialDecoder(
        in_channels=576
    ).to(device)

    decoder.load_state_dict(
        torch.load(
            WEIGHTS_DIR / "spatial_decoder_v1.pth",
            map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    decoder.eval()

    # Generate synthetic RGB input

    images = torch.rand(
        2, 3, 192, 256,
        device=device
    )

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(1, 3, 1, 1)

    images = (images - mean) / std

    # Complete model inference

    full_prediction = model(images)

    # Independent module inference

    features = encoder(images)

    modular_prediction = decoder(
        features,
        output_size=(192, 256)
    )

    # Verify interface

    assert features.shape == (2, 576, 6, 8)

    assert full_prediction.shape == (
        2, 1, 192, 256
    )

    assert modular_prediction.shape == (
        2, 1, 192, 256
    )

    assert torch.isfinite(features).all()
    assert torch.isfinite(full_prediction).all()
    assert torch.isfinite(modular_prediction).all()

    assert full_prediction.min().item() >= 0
    assert full_prediction.max().item() <= 1

    torch.testing.assert_close(
        full_prediction,
        modular_prediction,
        rtol=1e-5,
        atol=1e-6
    )

    difference = (
        full_prediction - modular_prediction
    ).abs().max().item()

    print("\nDevice:", device)

    print("Input shape:", tuple(images.shape))

    print("Encoder shape:", tuple(features.shape))

    print(
        "Decoder shape:",
        tuple(modular_prediction.shape)
    )

    print(
        "Prediction range:",
        full_prediction.min().item(),
        full_prediction.max().item()
    )

    print("Maximum prediction difference:", difference)

    print("\nComplete model loading: PASS")
    print("Independent encoder loading: PASS")
    print("Independent decoder loading: PASS")
    print("Tensor interface verification: PASS")
    print("Prediction equivalence: PASS")

    print("=" * 65)
    print("ALL PORTABLE INTEGRATION CHECKS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()