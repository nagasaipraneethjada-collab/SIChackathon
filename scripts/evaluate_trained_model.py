import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.dataloader import create_salicon_dataloaders
from models.spatial_model import SpatialSaliencyModel

from scripts.evaluate_baselines import (
    build_fixation_pool,
    evaluate_batch
)


# -------------------------------------------------
# Configuration
# -------------------------------------------------

SEED = 42
BATCH_SIZE = 8

CHECKPOINT_PATH = (
    ROOT / "checkpoints/spatial_v1/full/best.pth"
)

METADATA_PATH = (
    ROOT / "results/eda_salicon/salicon_metadata.csv"
)

BASELINE_PATH = (
    ROOT / "results/baselines/baseline_summary_full.csv"
)

OUTPUT_DIR = (
    ROOT / "results/spatial_v1/full/evaluation"
)

METRICS = [
    "cc",
    "sim",
    "kl",
    "mse",
    "nss",
    "fixation_auc",
    "sauc"
]


# -------------------------------------------------
# Device selection
# -------------------------------------------------

def get_device():

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# -------------------------------------------------
# Load trained model
# -------------------------------------------------

def load_trained_model(device):

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    model = SpatialSaliencyModel(
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)
    model.eval()

    return model, checkpoint


# -------------------------------------------------
# Main evaluation
# -------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate a limited number of images"
    )

    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = get_device()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata = pd.read_csv(METADATA_PATH)

    validation = metadata.loc[
        metadata["split"] == "val"
    ].reset_index(drop=True)

    total_images = len(validation)

    assert total_images == 5000

    if args.limit is not None:

        if not 1 <= args.limit <= total_images:
            raise ValueError(
                "Limit must be between 1 and 5000"
            )

        total_images = args.limit

    suffix = (
        "full"
        if args.limit is None
        else f"pilot_{args.limit}"
    )

    print("=" * 65)
    print("TRAINED SPATIAL MODEL EVALUATION")
    print("=" * 65)

    print("Device:", device)
    print("Seed:", SEED)
    print("Batch size:", BATCH_SIZE)
    print("Evaluation images:", total_images)

    # Load checkpoint

    model, checkpoint = load_trained_model(device)

    print("\nCheckpoint epoch:", checkpoint["epoch"])

    print(
        "Best validation loss:",
        checkpoint["best_val_loss"]
    )

    assert checkpoint["epoch"] == 15

    print(
        "Model parameters:",
        sum(p.numel() for p in model.parameters())
    )

    # Build complete validation fixation pool

    print("\nBuilding fixation pool...")

    pool = build_fixation_pool(validation)

    # Create DataLoader

    _, val_loader = create_salicon_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=0,
        seed=SEED,
        metadata_path=METADATA_PATH
    )

    records = []
    processed = 0

    start_time = time.perf_counter()

    progress = tqdm(
        total=total_images,
        desc="Evaluating trained model",
        unit="image"
    )

    # Inference only

    with torch.inference_mode():

        for batch in val_loader:

            remaining = total_images - processed

            if remaining <= 0:
                break

            images = batch["image"][:remaining]
            targets = batch["saliency"][:remaining]
            image_ids = batch["image_id"][:remaining]

            images = images.to(device)
            targets = targets.to(device)

            predictions = model(images)

            assert predictions.shape == targets.shape

            if not torch.isfinite(predictions).all():
                raise ValueError(
                    "Non-finite model predictions"
                )

            batch_records = evaluate_batch(
                "trained_model",
                predictions,
                targets,
                image_ids,
                pool
            )

            records.extend(batch_records)

            batch_size = images.shape[0]

            processed += batch_size

            progress.update(batch_size)

    progress.close()

    if device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    # -------------------------------------------------
    # Validate results
    # -------------------------------------------------

    results = pd.DataFrame(records)

    assert len(results) == total_images

    assert not results["image_id"].duplicated().any()

    assert np.isfinite(
        results[METRICS].to_numpy()
    ).all()

    expected_ids = set(
        validation["image_id"].iloc[:total_images]
    )

    assert set(results["image_id"]) == expected_ids

    # -------------------------------------------------
    # Calculate mean and standard deviation
    # -------------------------------------------------

    summary = (
        results.groupby("baseline")[METRICS]
        .mean()
        .reset_index()
    )

    std = (
        results.groupby("baseline")[METRICS]
        .std(ddof=0)
        .reset_index()
    )

    # -------------------------------------------------
    # Save evaluation results
    # -------------------------------------------------

    results.to_csv(
        OUTPUT_DIR / f"trained_per_image_{suffix}.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / f"trained_summary_{suffix}.csv",
        index=False
    )

    std.to_csv(
        OUTPUT_DIR / f"trained_std_{suffix}.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("TRAINED MODEL MEAN METRICS")
    print("=" * 65)

    print(summary.to_string(index=False))

    print("\nSTANDARD DEVIATION")
    print(std.to_string(index=False))

    # -------------------------------------------------
    # Full baseline comparison
    # -------------------------------------------------

    if args.limit is None:

        baselines = pd.read_csv(BASELINE_PATH)

        comparison = pd.concat(
            [baselines, summary],
            ignore_index=True
        )

        comparison.to_csv(
            OUTPUT_DIR / "final_model_comparison.csv",
            index=False
        )

        print("\n" + "=" * 65)
        print("FINAL BASELINE COMPARISON")
        print("=" * 65)

        print(comparison.to_string(index=False))

    # -------------------------------------------------
    # Performance summary
    # -------------------------------------------------

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETED")
    print("=" * 65)

    print("Evaluated images:", processed)

    print(
        "Evaluation time:",
        round(elapsed, 2),
        "seconds"
    )

    print(
        "Evaluation throughput:",
        round(processed / elapsed, 2),
        "images/sec"
    )

    print("Output directory:", OUTPUT_DIR)

    print("\nALL EVALUATION CHECKS PASSED")


if __name__ == "__main__":
    main()