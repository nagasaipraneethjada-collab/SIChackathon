
import sys

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from utils.fixations import (
    load_fixation_coordinates,
    create_fixation_map,
    load_fixation_map
)


OUTPUT_DIR = ROOT / "results/eda_salicon/figures"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def main():

    print("=" * 60)
    print("SALICON FIXATION MAP VERIFICATION")
    print("=" * 60)

    metadata = pd.read_csv(
        ROOT / "results/eda_salicon/salicon_metadata.csv"
    )

    train_samples = metadata[
        metadata["split"] == "train"
    ].sample(
        n=3,
        random_state=42
    )

    val_samples = metadata[
        metadata["split"] == "val"
    ].sample(
        n=3,
        random_state=42
    )

    samples = pd.concat(
        [train_samples, val_samples],
        ignore_index=True
    )

    fig, axes = plt.subplots(
        nrows=6,
        ncols=4,
        figsize=(16, 20)
    )

    for index, row in samples.iterrows():

        image_path = ROOT / row["image_path"]

        map_path = ROOT / row["map_path"]

        fixation_path = ROOT / row["fixation_path"]

        with Image.open(image_path) as image:

            image = np.array(
                image.convert("RGB")
            )

        with Image.open(map_path) as saliency:

            saliency = np.array(
                saliency.convert("L")
            )

        coordinates, resolution = (
            load_fixation_coordinates(fixation_path)
        )

        fixation_map = create_fixation_map(
            coordinates,
            resolution
        )

        direct_map = load_fixation_map(
            fixation_path
        )

        unique_count = len(
            np.unique(coordinates, axis=0)
        )

        print("\n" + "=" * 60)

        print("Image:", row["image_id"])
        print("Split:", row["split"])
        print("Resolution:", resolution)
        print("Raw fixations:", len(coordinates))
        print("Unique fixations:", unique_count)

        print(
            "Duplicate fixations:",
            len(coordinates) - unique_count
        )

        print("Fixation map shape:", fixation_map.shape)

        print(
            "Fixation map values:",
            np.unique(fixation_map)
        )

        print(
            "Active fixation pixels:",
            fixation_map.sum()
        )

        print(
            "X range:",
            coordinates[:, 0].min(),
            coordinates[:, 0].max()
        )

        print(
            "Y range:",
            coordinates[:, 1].min(),
            coordinates[:, 1].max()
        )

        # Verify dimensions
        assert resolution == (480, 640)

        assert image.shape == (480, 640, 3)

        assert saliency.shape == (480, 640)

        assert fixation_map.shape == (480, 640)

        # Verify binary representation
        assert np.array_equal(
            np.unique(fixation_map),
            np.array([0, 1])
        )

        assert fixation_map.sum() == unique_count

        assert np.array_equal(
            fixation_map,
            direct_map
        )

        print("VERIFICATION: PASS")

        # Column 1: Original image
        axes[index, 0].imshow(image)

        axes[index, 0].set_title(
            f"{row['split'].upper()} - Original"
        )

        # Column 2: Ground truth saliency
        axes[index, 1].imshow(
            saliency,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[index, 1].set_title(
            "Ground Truth Saliency"
        )

        # Column 3: Binary fixation map
        axes[index, 2].imshow(
            fixation_map,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[index, 2].set_title(
            f"Fixations ({unique_count})"
        )

        # Column 4: Fixations overlaid on image
        axes[index, 3].imshow(image)

        axes[index, 3].scatter(
            coordinates[:, 0],
            coordinates[:, 1],
            s=5,
            c="red",
            alpha=0.45
        )

        axes[index, 3].set_xlim(-0.5, 639.5)

        axes[index, 3].set_ylim(479.5, -0.5)

        axes[index, 3].set_title(
            "Fixation Overlay"
        )

        for ax in axes[index]:

            ax.axis("off")

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR / "09_fixation_visualization.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n" + "=" * 60)
    print("ALL FIXATION MAP TESTS PASSED")
    print("Visualization saved to:")
    print(output_path)
    print("=" * 60)


if __name__ == "__main__":
    main()
