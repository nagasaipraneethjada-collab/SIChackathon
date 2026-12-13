
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


from evaluation.fixation_metrics import (
    compute_fixation_metrics,
    resize_prediction
)

from utils.fixations import load_fixation_map

from utils.preprocessing import preprocess_image

from models.spatial_model import (
    SpatialSaliencyModel
)


def print_metrics(name, metrics):

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    for key, value in metrics.items():

        print(f"{key.upper()}: {value:.6f}")


def main():

    torch.manual_seed(42)

    rng = np.random.default_rng(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("FIXATION METRICS VERIFICATION")
    print("=" * 60)

    print("Device:", device)

    metadata = pd.read_csv(
        ROOT / "results/eda_salicon/salicon_metadata.csv"
    )

    sample = metadata[
        metadata["split"] == "val"
    ].iloc[0]

    fixation_map = load_fixation_map(
        ROOT / sample["fixation_path"]
    )

    print("Image:", sample["image_id"])

    print("Fixation map shape:", fixation_map.shape)

    print("Active fixation pixels:", fixation_map.sum())

    # =====================================
    # TEST 1: Ideal fixation prediction
    # =====================================

    perfect = fixation_map.astype(np.float64)

    metrics = compute_fixation_metrics(
        perfect,
        fixation_map
    )

    print_metrics(
        "TEST 1: IDEAL FIXATION PREDICTION",
        metrics
    )

    assert metrics["nss"] > 0

    assert abs(
        metrics["auc_judd"] - 1.0
    ) < 1e-6

    print("PASS")

    # =====================================
    # TEST 2: Random prediction
    # =====================================

    random_prediction = rng.random(
        fixation_map.shape
    )

    metrics = compute_fixation_metrics(
        random_prediction,
        fixation_map
    )

    print_metrics(
        "TEST 2: RANDOM PREDICTION",
        metrics
    )

    assert abs(metrics["nss"]) < 0.2

    assert abs(
        metrics["auc_judd"] - 0.5
    ) < 0.1

    print("PASS")

    # =====================================
    # TEST 3: Uniform prediction
    # =====================================

    uniform = np.full(
        fixation_map.shape,
        0.5
    )

    metrics = compute_fixation_metrics(
        uniform,
        fixation_map
    )

    print_metrics(
        "TEST 3: UNIFORM PREDICTION",
        metrics
    )

    assert abs(metrics["nss"]) < 1e-6

    assert abs(
        metrics["auc_judd"] - 0.5
    ) < 1e-6

    print("PASS")

    # =====================================
    # TEST 4: Inverted fixation prediction
    # =====================================

    inverted = 1.0 - perfect

    metrics = compute_fixation_metrics(
        inverted,
        fixation_map
    )

    print_metrics(
        "TEST 4: INVERTED PREDICTION",
        metrics
    )

    assert metrics["nss"] < 0

    assert abs(
        metrics["auc_judd"]
    ) < 1e-6

    print("PASS")

    # =====================================
    # TEST 5: Ground-truth saliency map
    # =====================================

    with Image.open(
        ROOT / sample["map_path"]
    ) as image:

        ground_truth = np.asarray(
            image.convert("L"),
            dtype=np.float64
        ) / 255.0

    metrics = compute_fixation_metrics(
        ground_truth,
        fixation_map
    )

    print_metrics(
        "TEST 5: GROUND TRUTH SALIENCY",
        metrics
    )

    assert metrics["nss"] > 0

    assert metrics["auc_judd"] > 0.5

    print("PASS")

    # =====================================
    # TEST 6: Actual spatial model
    # =====================================

    with Image.open(
        ROOT / sample["image_path"]
    ) as image:

        input_tensor = preprocess_image(
            image
        )

    input_tensor = input_tensor.unsqueeze(
        0
    ).to(device)

    model = SpatialSaliencyModel(
        pretrained=True
    ).to(device)

    model.eval()

    with torch.inference_mode():

        prediction = model(input_tensor)

        resized = resize_prediction(
            prediction,
            output_size=fixation_map.shape
        )

    prediction_map = (
        resized[0, 0]
        .cpu()
        .numpy()
    )

    print("\nMODEL OUTPUT SHAPES")

    print(
        "Original prediction:",
        prediction.shape
    )

    print(
        "Resized prediction:",
        resized.shape
    )

    print(
        "Fixation map:",
        fixation_map.shape
    )

    assert (
        prediction_map.shape
        == fixation_map.shape
    )

    metrics = compute_fixation_metrics(
        prediction_map,
        fixation_map
    )

    print_metrics(
        "TEST 6: UNTRAINED SPATIAL MODEL",
        metrics
    )

    assert all(
        np.isfinite(value)
        for value in metrics.values()
    )

    assert 0 <= metrics["auc_judd"] <= 1

    print("PASS")

    print("\n" + "=" * 60)
    print("ALL FIXATION METRIC TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":

    main()
