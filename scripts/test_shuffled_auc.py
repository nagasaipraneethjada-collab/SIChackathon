
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


from evaluation.shuffled_auc import (
    ShuffledFixationPool,
    shuffled_auc_metric
)

from evaluation.fixation_metrics import (
    resize_prediction
)

from utils.fixations import (
    load_fixation_coordinates,
    load_fixation_map
)

from utils.preprocessing import preprocess_image

from models.spatial_model import SpatialSaliencyModel


def main():

    torch.manual_seed(42)

    rng = np.random.default_rng(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("SHUFFLED AUC VERIFICATION")
    print("=" * 60)

    print("Device:", device)

    metadata = pd.read_csv(
        ROOT / "results/eda_salicon/salicon_metadata.csv"
    )

    validation = metadata[
        metadata["split"] == "val"
    ].reset_index(drop=True)

    # Use 100 images for initial verification

    samples = validation.iloc[:100]

    pool = ShuffledFixationPool(
        resolution=(480, 640)
    )

    for _, row in samples.iterrows():

        coordinates, resolution = (
            load_fixation_coordinates(
                ROOT / row["fixation_path"]
            )
        )

        assert resolution == (480, 640)

        pool.add_image(
            row["image_id"],
            coordinates
        )

    print("\nFIXATION POOL")

    print("Images in pool:", len(pool))

    sample = samples.iloc[0]

    image_id = sample["image_id"]

    fixation_map = load_fixation_map(
        ROOT / sample["fixation_path"]
    )

    negatives = pool.get_negative_coordinates(
        image_id
    )

    expected_negatives = sum(
        len(points)
        for other_id, points
        in pool.coordinates.items()
        if other_id != image_id
    )

    assert len(negatives) == expected_negatives

    print("Evaluation image:", image_id)

    print("Positive pixels:", fixation_map.sum())

    print("Negative candidates:", len(negatives))

    print("Current image excluded: PASS")

    def evaluate(name, prediction):

        score = shuffled_auc_metric(
            prediction,
            fixation_map,
            negatives,
            repetitions=10,
            seed=42
        )

        print("\n" + "=" * 50)

        print(name)

        print("=" * 50)

        print(f"sAUC: {score:.6f}")

        assert np.isfinite(score)

        assert 0 <= score <= 1

        return score

    # TEST 1: Ideal prediction

    perfect = fixation_map.astype(np.float64)

    score = evaluate(
        "TEST 1: IDEAL PREDICTION",
        perfect
    )

    assert abs(score - 1.0) < 1e-6

    print("PASS")

    # TEST 2: Random prediction

    random_prediction = rng.random(
        fixation_map.shape
    )

    score = evaluate(
        "TEST 2: RANDOM PREDICTION",
        random_prediction
    )

    assert abs(score - 0.5) < 0.1

    print("PASS")

    # TEST 3: Uniform prediction

    uniform = np.full(
        fixation_map.shape,
        0.5
    )

    score = evaluate(
        "TEST 3: UNIFORM PREDICTION",
        uniform
    )

    assert abs(score - 0.5) < 1e-6

    print("PASS")

    # TEST 4: Inverted prediction

    inverted = 1.0 - perfect

    score = evaluate(
        "TEST 4: INVERTED PREDICTION",
        inverted
    )

    assert abs(score) < 1e-6

    print("PASS")

    # TEST 5: Ground-truth saliency

    with Image.open(
        ROOT / sample["map_path"]
    ) as image:

        ground_truth = np.asarray(
            image.convert("L"),
            dtype=np.float64
        ) / 255.0

    evaluate(
        "TEST 5: GROUND TRUTH SALIENCY",
        ground_truth
    )

    print("PASS")

    # TEST 6: Untrained spatial model

    with Image.open(
        ROOT / sample["image_path"]
    ) as image:

        input_tensor = preprocess_image(image)

    input_tensor = (
        input_tensor.unsqueeze(0).to(device)
    )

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
        resized[0, 0].cpu().numpy()
    )

    evaluate(
        "TEST 6: UNTRAINED MODEL",
        prediction_map
    )

    print("PASS")

    # TEST 7: Reproducibility

    score1 = shuffled_auc_metric(
        prediction_map,
        fixation_map,
        negatives,
        repetitions=10,
        seed=42
    )

    score2 = shuffled_auc_metric(
        prediction_map,
        fixation_map,
        negatives,
        repetitions=10,
        seed=42
    )

    print("\n" + "=" * 50)

    print("TEST 7: REPRODUCIBILITY")

    print("=" * 50)

    print("First score:", score1)

    print("Second score:", score2)

    assert score1 == score2

    print("PASS")

    print("\n" + "=" * 60)

    print("ALL SHUFFLED AUC TESTS PASSED")

    print("=" * 60)


if __name__ == "__main__":

    main()
