
import sys
import time

from pathlib import Path

import numpy as np
import pandas as pd

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


from utils.fixations import (
    load_fixation_coordinates
)

from evaluation.efficient_fixation_pool import (
    EfficientFixationPool,
    efficient_shuffled_auc
)


def main():

    print("=" * 60)
    print("EFFICIENT FIXATION POOL VERIFICATION")
    print("=" * 60)

    metadata = pd.read_csv(
        ROOT / "results/eda_salicon/salicon_metadata.csv"
    )

    validation = metadata[
        metadata["split"] == "val"
    ].reset_index(drop=True)

    assert len(validation) == 5000

    pool = EfficientFixationPool(
        resolution=(480, 640)
    )

    start_time = time.perf_counter()

    for _, row in tqdm(
        validation.iterrows(),
        total=len(validation),
        desc="Building fixation pool"
    ):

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

    pool.finalize()

    elapsed = time.perf_counter() - start_time

    print("\nPOOL STATISTICS")

    print("Images:", len(pool))

    print("Total fixation entries:", len(pool.pool))

    print("Data type:", pool.pool.dtype)

    print(
        "Flat pool memory:",
        f"{pool.pool.nbytes / 1024**2:.2f} MiB"
    )

    print(
        "Build time:",
        f"{elapsed:.2f} seconds"
    )

    assert len(pool) == 5000

    assert len(pool.pool) == 2564787

    image_id = validation.iloc[0]["image_id"]

    positives = pool.get_positive_indices(
        image_id
    )

    rng = np.random.default_rng(42)

    negatives = pool.sample_negatives(
        image_id,
        len(positives),
        rng
    )

    print("\nNEGATIVE SAMPLING")

    print("Image:", image_id)

    print("Positive pixels:", len(positives))

    print("Negative samples:", len(negatives))

    overlap = np.intersect1d(
        positives,
        negatives
    )

    print("Positive-negative overlap:", len(overlap))

    assert len(overlap) == 0

    assert len(negatives) == len(positives)

    print("PASS")

    perfect = np.zeros(
        480 * 640,
        dtype=np.float64
    )

    perfect[positives] = 1.0

    perfect = perfect.reshape(480, 640)

    random_prediction = rng.random(
        (480, 640)
    )

    uniform = np.full(
        (480, 640),
        0.5
    )

    inverted = 1.0 - perfect

    tests = [

        ("IDEAL", perfect, 1.0, 1e-6),

        ("RANDOM", random_prediction, 0.5, 0.1),

        ("UNIFORM", uniform, 0.5, 1e-6),

        ("INVERTED", inverted, 0.0, 1e-6)

    ]

    for name, prediction, expected, tolerance in tests:

        start_time = time.perf_counter()

        score = efficient_shuffled_auc(
            prediction,
            image_id,
            pool,
            repetitions=10,
            seed=42
        )

        elapsed = time.perf_counter() - start_time

        print("\n" + "=" * 50)

        print(name)

        print(f"sAUC: {score:.6f}")

        print(
            f"Evaluation time: {elapsed * 1000:.2f} ms"
        )

        assert abs(score - expected) < tolerance

        print("PASS")

    score1 = efficient_shuffled_auc(
        random_prediction,
        image_id,
        pool,
        seed=42
    )

    score2 = efficient_shuffled_auc(
        random_prediction,
        image_id,
        pool,
        seed=42
    )

    assert score1 == score2

    print("\nReproducibility: PASS")

    print("\n" + "=" * 60)

    print("ALL EFFICIENT FIXATION POOL TESTS PASSED")

    print("=" * 60)


if __name__ == "__main__":

    main()
