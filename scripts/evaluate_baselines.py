
import sys
import time
import argparse

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


from datasets.dataloader import (
    create_salicon_dataloaders
)

from models.spatial_model import (
    SpatialSaliencyModel
)

from evaluation.saliency_metrics import (
    compute_saliency_metrics
)

from evaluation.fixation_metrics import (
    compute_fixation_metrics,
    resize_prediction
)

from evaluation.efficient_fixation_pool import (
    EfficientFixationPool,
    efficient_shuffled_auc
)

from utils.fixations import (
    load_fixation_coordinates
)


SEED = 42

BATCH_SIZE = 8

ORIGINAL_SIZE = (480, 640)

MODEL_SIZE = (192, 256)

OUTPUT_DIR = ROOT / "results/baselines"

BASELINES = [
    "uniform",
    "centre_bias",
    "untrained_model"
]


def load_centre_bias():

    path = (
        ROOT
        / "results/eda_salicon"
        / "average_train_saliency.npy"
    )

    saliency = np.load(path).astype(
        np.float32
    )

    assert saliency.shape == ORIGINAL_SIZE

    assert np.isfinite(saliency).all()

    assert saliency.min() >= 0

    assert saliency.std() > 0

    # Scale to [0, 1] if stored as 8-bit intensity.

    if saliency.max() > 1.0:

        assert saliency.max() <= 255.0

        saliency = saliency / 255.0

    assert saliency.max() <= 1.0

    return torch.from_numpy(
        saliency
    ).unsqueeze(0).unsqueeze(0)


def build_fixation_pool(validation):

    pool = EfficientFixationPool(
        resolution=ORIGINAL_SIZE
    )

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

        assert resolution == ORIGINAL_SIZE

        pool.add_image(
            row["image_id"],
            coordinates
        )

    pool.finalize()

    return pool


def create_binary_map(pool, image_id):

    fixation_map = np.zeros(
        ORIGINAL_SIZE[0] * ORIGINAL_SIZE[1],
        dtype=np.uint8
    )

    positives = pool.get_positive_indices(
        image_id
    )

    fixation_map[positives] = 1

    return fixation_map.reshape(
        ORIGINAL_SIZE
    )


def evaluate_batch(
    baseline_name,
    predictions,
    targets,
    image_ids,
    pool
):

    map_metrics = compute_saliency_metrics(
        predictions,
        targets,
        reduction="none"
    )

    map_metrics = {
        name: values.cpu().numpy()
        for name, values in map_metrics.items()
    }

    resized_predictions = resize_prediction(
        predictions,
        output_size=ORIGINAL_SIZE
    )

    resized_predictions = (
        resized_predictions[:, 0]
        .cpu()
        .numpy()
    )

    records = []

    for index, image_id in enumerate(image_ids):

        prediction = resized_predictions[index]

        fixation_map = create_binary_map(
            pool,
            image_id
        )

        fixation_metrics = (
            compute_fixation_metrics(
                prediction,
                fixation_map
            )
        )

        sauc = efficient_shuffled_auc(
            prediction,
            image_id,
            pool,
            repetitions=10,
            seed=SEED
        )

        record = {

            "image_id": image_id,

            "baseline": baseline_name,

            "cc": float(
                map_metrics["cc"][index]
            ),

            "sim": float(
                map_metrics["sim"][index]
            ),

            "kl": float(
                map_metrics["kl"][index]
            ),

            "mse": float(
                map_metrics["mse"][index]
            ),

            "nss": fixation_metrics["nss"],

            "fixation_auc": (
                fixation_metrics["auc_judd"]
            ),

            "sauc": sauc
        }

        records.append(record)

    return records


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional validation image limit."
    )

    args = parser.parse_args()

    if args.limit is not None:

        if not 1 <= args.limit <= 5000:

            raise ValueError(
                "Limit must be between 1 and 5000."
            )

    torch.manual_seed(SEED)

    np.random.seed(SEED)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("SALICON BASELINE EVALUATION")
    print("=" * 60)

    print("Device:", device)

    print("Seed:", SEED)

    print("Batch size:", BATCH_SIZE)

    print("Model resolution:", MODEL_SIZE)

    print("Fixation resolution:", ORIGINAL_SIZE)

    metadata = pd.read_csv(
        ROOT
        / "results/eda_salicon"
        / "salicon_metadata.csv"
    )

    validation = metadata[
        metadata["split"] == "val"
    ].reset_index(drop=True)

    assert len(validation) == 5000

    pool = build_fixation_pool(
        validation
    )

    print("\nFixation pool images:", len(pool))

    print("Fixation entries:", len(pool.pool))

    _, val_loader = (
        create_salicon_dataloaders(
            batch_size=BATCH_SIZE,
            num_workers=0,
            seed=SEED
        )
    )

    centre_bias = load_centre_bias()

    centre_bias = F.interpolate(
        centre_bias,
        size=MODEL_SIZE,
        mode="bilinear",
        align_corners=False,
        antialias=True
    ).to(device)

    model = SpatialSaliencyModel(
        pretrained=True
    ).to(device)

    model.eval()

    total_images = (
        args.limit
        if args.limit is not None
        else len(validation)
    )

    records = []

    processed = 0

    start_time = time.perf_counter()

    progress = tqdm(
        total=total_images,
        desc="Evaluating baselines",
        unit="image"
    )

    with torch.inference_mode():

        for batch in val_loader:

            remaining = total_images - processed

            if remaining <= 0:
                break

            images = batch["image"][
                :remaining
            ].to(device)

            targets = batch["saliency"][
                :remaining
            ].to(device)

            image_ids = batch["image_id"][
                :remaining
            ]

            batch_size = images.shape[0]

            # Baseline 1: Uniform

            uniform_predictions = (
                torch.full_like(
                    targets,
                    0.5
                )
            )

            # Baseline 2: Centre bias

            centre_predictions = (
                centre_bias.expand(
                    batch_size,
                    -1,
                    -1,
                    -1
                )
            )

            # Baseline 3: Untrained model

            model_predictions = model(
                images
            )

            predictions = {

                "uniform": uniform_predictions,

                "centre_bias": centre_predictions,

                "untrained_model": model_predictions
            }

            for name, prediction in (
                predictions.items()
            ):

                batch_records = evaluate_batch(
                    name,
                    prediction,
                    targets,
                    image_ids,
                    pool
                )

                records.extend(
                    batch_records
                )

            processed += batch_size

            progress.update(batch_size)

    progress.close()

    elapsed = (
        time.perf_counter() - start_time
    )

    df = pd.DataFrame(records)

    metric_columns = [
        "cc",
        "sim",
        "kl",
        "mse",
        "nss",
        "fixation_auc",
        "sauc"
    ]

    assert len(df) == total_images * 3

    assert not df.duplicated(
        ["image_id", "baseline"]
    ).any()

    assert np.isfinite(
        df[metric_columns].to_numpy()
    ).all()

    summary = df.groupby(
        "baseline"
    )[metric_columns].mean()

    summary = summary.reindex(
        BASELINES
    )

    std_summary = df.groupby(
        "baseline"
    )[metric_columns].std(ddof=0)

    std_summary = std_summary.reindex(
        BASELINES
    )

    suffix = (
        f"pilot_{total_images}"
        if args.limit is not None
        else "full"
    )

    df.to_csv(
        OUTPUT_DIR
        / f"baseline_per_image_{suffix}.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR
        / f"baseline_summary_{suffix}.csv"
    )

    std_summary.to_csv(
        OUTPUT_DIR
        / f"baseline_std_{suffix}.csv"
    )

    print("\n" + "=" * 60)

    print("BASELINE EVALUATION RESULTS")

    print("=" * 60)

    print(
        summary.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nImages evaluated:", processed)

    print("Total evaluation records:", len(df))

    print(
        "Evaluation time:",
        f"{elapsed:.2f} seconds"
    )

    print(
        "Average time per image (all baselines):",
        f"{elapsed / processed:.4f} seconds"
    )

    print("\nResults saved to:", OUTPUT_DIR)

    print("=" * 60)

    print("BASELINE EVALUATION COMPLETED")

    print("=" * 60)


if __name__ == "__main__":

    main()
