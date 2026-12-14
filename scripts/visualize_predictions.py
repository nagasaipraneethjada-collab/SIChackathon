import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.spatial_model import SpatialSaliencyModel
from utils.preprocessing import preprocess_image


# -------------------------------------------------
# Configuration
# -------------------------------------------------

SEED = 42
SAMPLES_PER_GROUP = 6

CHECKPOINT_PATH = (
    ROOT / "checkpoints/spatial_v1/full/best.pth"
)

METADATA_PATH = (
    ROOT / "results/eda_salicon/salicon_metadata.csv"
)

RESULTS_PATH = (
    ROOT / "results/spatial_v1/full/evaluation/"
    "trained_per_image_full.csv"
)

CENTRE_BIAS_PATH = (
    ROOT / "results/eda_salicon/"
    "average_train_saliency.npy"
)

OUTPUT_DIR = (
    ROOT / "results/spatial_v1/full/qualitative"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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
# Load model
# -------------------------------------------------

def load_model(device):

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

    print("Checkpoint epoch:", checkpoint["epoch"])

    assert checkpoint["epoch"] == 15

    return model


# -------------------------------------------------
# Select evaluation samples
# -------------------------------------------------

def select_samples(results):

    ranked = results.sort_values(
        ["cc", "image_id"],
        ascending=[False, True]
    ).reset_index(drop=True)

    best = ranked.head(
        SAMPLES_PER_GROUP
    ).copy()

    worst = ranked.tail(
        SAMPLES_PER_GROUP
    ).sort_values("cc").copy()

    median_index = len(ranked) // 2

    median = ranked.iloc[
        median_index - 3:
        median_index + 3
    ].copy()

    selected_ids = set(
        pd.concat(
            [best, median, worst]
        )["image_id"]
    )

    remaining = ranked.loc[
        ~ranked["image_id"].isin(selected_ids)
    ]

    random_samples = remaining.sample(
        n=SAMPLES_PER_GROUP,
        random_state=SEED
    ).copy()

    return {
        "best": best,
        "median": median,
        "worst": worst,
        "random": random_samples
    }


# -------------------------------------------------
# Generate model prediction
# -------------------------------------------------

@torch.inference_mode()
def predict(model, image, device):

    tensor = preprocess_image(image)

    tensor = tensor.unsqueeze(0).to(device)

    prediction = model(tensor)

    prediction = F.interpolate(
        prediction,
        size=(480, 640),
        mode="bilinear",
        align_corners=False
    )

    prediction = (
        prediction.squeeze()
        .cpu()
        .numpy()
    )

    assert prediction.shape == (480, 640)
    assert np.isfinite(prediction).all()

    return np.clip(prediction, 0, 1)


# -------------------------------------------------
# Visualize one sample group
# -------------------------------------------------

def visualize_group(
    group_name,
    samples,
    metadata,
    model,
    centre_bias,
    device
):

    columns = [
        "Original image",
        "Ground truth",
        "Prediction",
        "Centre bias",
        "Prediction overlay",
        "Absolute error"
    ]

    fig, axes = plt.subplots(
        len(samples),
        6,
        figsize=(20, 3.2 * len(samples))
    )

    for row_index, (_, sample) in enumerate(
        samples.iterrows()
    ):

        image_id = sample["image_id"]

        info = metadata.loc[
            metadata["image_id"] == image_id
        ].iloc[0]

        # Load original image

        with Image.open(
            ROOT / info["image_path"]
        ) as img:

            image = img.convert("RGB")

        # Load ground-truth saliency map

        with Image.open(
            ROOT / info["map_path"]
        ) as img:

            ground_truth = (
                np.asarray(
                    img.convert("L"),
                    dtype=np.float32
                ) / 255.0
            )

        # Generate prediction

        prediction = predict(
            model,
            image,
            device
        )

        assert ground_truth.shape == prediction.shape

        # Absolute pixel error

        error = np.abs(
            prediction - ground_truth
        )

        # Original image

        axes[row_index, 0].imshow(image)

        # Ground truth

        axes[row_index, 1].imshow(
            ground_truth,
            cmap="hot",
            vmin=0,
            vmax=1
        )

        # Prediction

        axes[row_index, 2].imshow(
            prediction,
            cmap="hot",
            vmin=0,
            vmax=1
        )

        # Centre-bias baseline

        axes[row_index, 3].imshow(
            centre_bias,
            cmap="hot",
            vmin=0,
            vmax=1
        )

        # Prediction overlay

        axes[row_index, 4].imshow(image)

        axes[row_index, 4].imshow(
            prediction,
            cmap="jet",
            alpha=0.45 * prediction,
            vmin=0,
            vmax=1
        )

        # Error map

        axes[row_index, 5].imshow(
            error,
            cmap="magma",
            vmin=0,
            vmax=1
        )

        # Add metric information

        axes[row_index, 0].set_xlabel(
            f"{image_id}\n"
            f"CC: {sample['cc']:.4f} | "
            f"SIM: {sample['sim']:.4f}\n"
            f"NSS: {sample['nss']:.4f} | "
            f"sAUC: {sample['sauc']:.4f}",
            fontsize=8
        )

        for col in range(6):

            ax = axes[row_index, col]

            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(False)

            if row_index == 0:
                ax.set_title(
                    columns[col],
                    fontsize=12
                )

        print(
            f"{group_name.upper()} | "
            f"{image_id} | "
            f"CC={sample['cc']:.4f} | "
            f"sAUC={sample['sauc']:.4f}"
        )

    fig.suptitle(
        f"Spatial Saliency Predictions: "
        f"{group_name.capitalize()} Samples",
        fontsize=18
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.97]
    )

    output_path = (
        OUTPUT_DIR /
        f"{group_name}_predictions.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path.name)


# -------------------------------------------------
# Main
# -------------------------------------------------

def main():

    device = get_device()

    print("=" * 65)
    print("QUALITATIVE SALIENCY VISUALIZATION")
    print("=" * 65)

    print("Device:", device)

    metadata = pd.read_csv(METADATA_PATH)

    metadata = metadata.loc[
        metadata["split"] == "val"
    ].copy()

    results = pd.read_csv(RESULTS_PATH)

    assert len(results) == 5000
    assert results["image_id"].is_unique
    assert metadata["image_id"].is_unique

    assert set(results["image_id"]) == set(
        metadata["image_id"]
    )

    centre_bias = np.load(
        CENTRE_BIAS_PATH
    ).astype(np.float32)

    assert centre_bias.shape == (480, 640)
    assert np.isfinite(centre_bias).all()
    assert centre_bias.min() >= 0
    assert centre_bias.max() <= 1

    model = load_model(device)

    groups = select_samples(results)

    selected_records = []

    for group_name, samples in groups.items():

        print("\n" + "-" * 65)
        print("GROUP:", group_name.upper())
        print("-" * 65)

        assert len(samples) == SAMPLES_PER_GROUP

        selected = samples.copy()
        selected["group"] = group_name

        selected_records.append(selected)

        visualize_group(
            group_name,
            samples,
            metadata,
            model,
            centre_bias,
            device
        )

    selected_df = pd.concat(
        selected_records,
        ignore_index=True
    )

    assert len(selected_df) == 24
    assert selected_df["image_id"].is_unique

    selected_df.to_csv(
        OUTPUT_DIR / "selected_samples.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("QUALITATIVE VISUALIZATION COMPLETED")
    print("=" * 65)

    print("Total selected images:", len(selected_df))

    print("\nCC statistics by group:")

    print(
        selected_df.groupby("group")["cc"]
        .agg(["min", "mean", "max"])
        .to_string()
    )

    print("\nOutput directory:", OUTPUT_DIR)

    print("\nALL VISUALIZATION CHECKS PASSED")


if __name__ == "__main__":
    main()