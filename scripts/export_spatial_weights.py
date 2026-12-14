import sys
import json
import hashlib
from pathlib import Path

import torch
import pandas as pd

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.spatial_model import SpatialSaliencyModel
from utils.preprocessing import preprocess_image


# -------------------------------------------------
# Configuration
# -------------------------------------------------

SEED = 42

CHECKPOINT_PATH = (
    ROOT / "checkpoints/spatial_v1/full/best.pth"
)

METADATA_PATH = (
    ROOT / "results/eda_salicon/salicon_metadata.csv"
)

OUTPUT_DIR = (
    ROOT / "checkpoints/spatial_v1/export"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------
# Convert state dictionary to CPU
# -------------------------------------------------

def cpu_state_dict(module):

    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


# -------------------------------------------------
# Calculate file checksum
# -------------------------------------------------

def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# -------------------------------------------------
# Main
# -------------------------------------------------

@torch.inference_mode()
def main():

    torch.manual_seed(SEED)

    device = torch.device("cpu")

    print("=" * 65)
    print("TRAINED SPATIAL MODEL EXPORT")
    print("=" * 65)

    print("Export device:", device)

    # Load original training checkpoint

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    assert checkpoint["epoch"] == 15

    model = SpatialSaliencyModel(
        pretrained=False
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])

    print(
        "Best validation loss:",
        checkpoint["best_val_loss"]
    )

    # ---------------------------------------------
    # Export complete model and individual modules
    # ---------------------------------------------

    exports = {
        "spatial_model_v1.pth": model,
        "spatial_encoder_v1.pth": model.encoder,
        "spatial_decoder_v1.pth": model.decoder
    }

    file_records = {}

    print("\nEXPORTING WEIGHTS")

    for filename, module in exports.items():

        path = OUTPUT_DIR / filename

        state_dict = cpu_state_dict(module)

        assert all(
            tensor.device.type == "cpu"
            for tensor in state_dict.values()
        )

        assert all(
            torch.isfinite(tensor).all().item()
            for tensor in state_dict.values()
        )

        torch.save(state_dict, path)

        file_records[filename] = {
            "size_bytes": path.stat().st_size,
            "size_mb": path.stat().st_size / 1e6,
            "sha256": calculate_sha256(path)
        }

        print(
            f"{filename}: "
            f"{path.stat().st_size / 1e6:.4f} MB"
        )

    # ---------------------------------------------
    # Load exported complete model
    # ---------------------------------------------

    exported_model = SpatialSaliencyModel(
        pretrained=False
    ).to(device)

    exported_model.load_state_dict(
        torch.load(
            OUTPUT_DIR / "spatial_model_v1.pth",
            map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    exported_model.eval()

    # ---------------------------------------------
    # Load separately exported modules
    # ---------------------------------------------

    modular_model = SpatialSaliencyModel(
        pretrained=False
    ).to(device)

    modular_model.encoder.load_state_dict(
        torch.load(
            OUTPUT_DIR / "spatial_encoder_v1.pth",
            map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    modular_model.decoder.load_state_dict(
        torch.load(
            OUTPUT_DIR / "spatial_decoder_v1.pth",
            map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    modular_model.eval()

    # ---------------------------------------------
    # Select real validation images
    # ---------------------------------------------

    metadata = pd.read_csv(METADATA_PATH)

    validation = metadata.loc[
        metadata["split"] == "val"
    ]

    samples = validation.sample(
        n=8,
        random_state=SEED
    )

    images = []

    for _, sample in samples.iterrows():

        with Image.open(
            ROOT / sample["image_path"]
        ) as image:

            tensor = preprocess_image(image)

        images.append(tensor)

    inputs = torch.stack(images).to(device)

    assert inputs.shape == (8, 3, 192, 256)

    # ---------------------------------------------
    # Prediction equivalence verification
    # ---------------------------------------------

    reference_prediction = model(inputs)

    exported_prediction = exported_model(inputs)

    modular_features = modular_model.encode(inputs)

    modular_prediction = modular_model.decode(
        modular_features,
        output_size=(192, 256)
    )

    assert modular_features.shape == (8, 576, 6, 8)

    assert reference_prediction.shape == (
        8, 1, 192, 256
    )

    full_difference = (
        reference_prediction - exported_prediction
    ).abs().max().item()

    modular_difference = (
        reference_prediction - modular_prediction
    ).abs().max().item()

    torch.testing.assert_close(
        reference_prediction,
        exported_prediction,
        rtol=1e-5,
        atol=1e-6
    )

    torch.testing.assert_close(
        reference_prediction,
        modular_prediction,
        rtol=1e-5,
        atol=1e-6
    )

    print("\n" + "=" * 65)
    print("EXPORT VERIFICATION")
    print("=" * 65)

    print("Input shape:", tuple(inputs.shape))

    print(
        "Encoder output:",
        tuple(modular_features.shape)
    )

    print(
        "Decoder output:",
        tuple(modular_prediction.shape)
    )

    print(
        "Full model maximum difference:",
        full_difference
    )

    print(
        "Modular model maximum difference:",
        modular_difference
    )

    print("Complete model verification: PASS")
    print("Separate module verification: PASS")

    # ---------------------------------------------
    # Generate model metadata
    # ---------------------------------------------

    model_metadata = {
        "model_name": "spatial_mobilenetv3_v1",
        "encoder": "MobileNetV3-Small",
        "training_dataset": "SALICON 2017",
        "training_images": 10000,
        "validation_images": 5000,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "best_validation_loss": float(
            checkpoint["best_val_loss"]
        ),
        "precision": "float32",
        "export_device": "cpu",
        "pytorch_version": str(torch.__version__),
        "total_parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "encoder_parameters": sum(
            p.numel() for p in model.encoder.parameters()
        ),
        "decoder_parameters": sum(
            p.numel() for p in model.decoder.parameters()
        ),
        "input_shape": ["B", 3, 192, 256],
        "encoder_output_shape": ["B", 576, 6, 8],
        "output_shape": ["B", 1, 192, 256],
        "preprocessing": {
            "color_mode": "RGB",
            "resize": [192, 256],
            "interpolation": "bilinear",
            "antialias": True,
            "pixel_range_before_normalization": [0, 1],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225]
        },
        "output_activation": "sigmoid",
        "output_range": [0, 1],
        "verification": {
            "samples": 8,
            "full_model_max_difference": full_difference,
            "modular_model_max_difference": modular_difference
        },
        "files": file_records
    }

    metadata_path = OUTPUT_DIR / "model_metadata.json"

    with open(metadata_path, "w") as file:

        json.dump(
            model_metadata,
            file,
            indent=4
        )

    print("\nSaved:", metadata_path.name)

    print("\n" + "=" * 65)
    print("ALL MODEL EXPORT CHECKS PASSED")
    print("=" * 65)

    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()