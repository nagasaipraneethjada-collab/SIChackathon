
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from PIL import Image
from tqdm import tqdm


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "results/eda_salicon"
FIGURE_DIR = OUTPUT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

metadata = pd.read_csv(
    OUTPUT_DIR / "salicon_metadata.csv"
)

stats = pd.read_csv(
    OUTPUT_DIR / "salicon_statistics.csv"
)

annotated = stats[
    stats["split"].isin(["train", "val"])
].copy()

sns.set_theme(style="whitegrid")

plt.rcParams["figure.dpi"] = 150

print("=" * 60)
print("SALICON - EDA VISUALIZATION")
print("=" * 60)


def save_figure(name):

    path = FIGURE_DIR / name

    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()

    print("Saved:", name)


# ==========================================
# 2. DATASET SPLIT DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

counts = metadata["split"].value_counts().reindex(
    ["train", "val", "test"]
)

ax = sns.barplot(
    x=counts.index,
    y=counts.values,
    hue=counts.index,
    palette="Set2",
    legend=False
)

for container in ax.containers:
    ax.bar_label(container)

plt.title("SALICON Dataset Split Distribution")
plt.xlabel("Dataset Split")
plt.ylabel("Number of Images")

save_figure("01_dataset_distribution.png")


# ==========================================
# 3. IMAGE COLOUR MODES
# ==========================================

plt.figure(figsize=(7, 5))

modes = stats["image_mode"].value_counts()

ax = sns.barplot(
    x=modes.index,
    y=modes.values,
    hue=modes.index,
    palette="Set2",
    legend=False
)

plt.yscale("log")

for container in ax.containers:
    ax.bar_label(container)

plt.title("Image Colour Mode Distribution")
plt.xlabel("Colour Mode")
plt.ylabel("Number of Images (Log Scale)")

save_figure("02_image_colour_modes.png")


# ==========================================
# 4. MEAN SALIENCY INTENSITY
# ==========================================

plt.figure(figsize=(9, 5))

sns.histplot(
    data=annotated,
    x="map_mean",
    hue="split",
    bins=50,
    kde=True,
    element="step"
)

plt.title("Mean Saliency Intensity Distribution")
plt.xlabel("Mean Pixel Intensity")
plt.ylabel("Frequency")

save_figure("03_mean_saliency_intensity.png")


# ==========================================
# 5. SALIENCY STANDARD DEVIATION
# ==========================================

plt.figure(figsize=(9, 5))

sns.histplot(
    data=annotated,
    x="map_std",
    hue="split",
    bins=50,
    kde=True,
    element="step"
)

plt.title("Saliency Intensity Standard Deviation")
plt.xlabel("Pixel Intensity Standard Deviation")
plt.ylabel("Frequency")

save_figure("04_saliency_standard_deviation.png")


# ==========================================
# 6. NONZERO PIXEL RATIO
# ==========================================

plt.figure(figsize=(9, 5))

sns.histplot(
    data=annotated,
    x="nonzero_ratio",
    hue="split",
    bins=50,
    kde=True,
    element="step"
)

plt.title("Nonzero Saliency Pixel Ratio")
plt.xlabel("Nonzero Pixel Ratio")
plt.ylabel("Frequency")

save_figure("05_nonzero_pixel_ratio.png")


# ==========================================
# 7. INTENSITY VS NONZERO RATIO
# ==========================================

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=annotated,
    x="nonzero_ratio",
    y="map_mean",
    hue="split",
    alpha=0.3,
    s=12
)

plt.title("Saliency Intensity vs Nonzero Pixel Ratio")
plt.xlabel("Nonzero Pixel Ratio")
plt.ylabel("Mean Saliency Intensity")

save_figure("06_intensity_vs_nonzero_ratio.png")


# ==========================================
# 8. ACTUAL DATASET SAMPLE VISUALIZATION
# ==========================================

samples = metadata[
    metadata["split"] == "train"
].sample(
    n=6,
    random_state=42
)

fig, axes = plt.subplots(
    nrows=6,
    ncols=3,
    figsize=(12, 20)
)

for i, row in enumerate(
    samples.itertuples(index=False)
):

    with Image.open(ROOT / row.image_path) as img:

        image = np.array(
            img.convert("RGB")
        )

    with Image.open(ROOT / row.map_path) as sal:

        saliency = np.array(
            sal.convert("L"),
            dtype=np.float32
        ) / 255.0

    # Original image
    axes[i, 0].imshow(image)
    axes[i, 0].set_title(
        row.image_id[-12:]
    )

    # Ground-truth saliency map
    axes[i, 1].imshow(
        saliency,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[i, 1].set_title(
        "Ground Truth"
    )

    # Saliency overlay
    axes[i, 2].imshow(image)

    axes[i, 2].imshow(
        saliency,
        cmap="jet",
        alpha=0.65 * saliency,
        vmin=0,
        vmax=1
    )

    axes[i, 2].set_title(
        "Attention Overlay"
    )

    for ax in axes[i]:
        ax.axis("off")

fig.suptitle(
    "SALICON Training Samples",
    fontsize=18
)

save_figure("07_salicon_sample_visualization.png")


# ==========================================
# 9. AVERAGE SALIENCY MAP
# ==========================================

train_data = metadata[
    metadata["split"] == "train"
]

average_map = np.zeros(
    (480, 640),
    dtype=np.float64
)

for row in tqdm(
    train_data.itertuples(index=False),
    total=len(train_data),
    desc="Computing average saliency map"
):

    with Image.open(ROOT / row.map_path) as sal:

        saliency = np.array(
            sal.convert("L"),
            dtype=np.float32
        ) / 255.0

    average_map += saliency

average_map /= len(train_data)

plt.figure(figsize=(9, 6))

plt.imshow(
    average_map,
    cmap="hot"
)

plt.colorbar(
    label="Mean Normalized Pixel Intensity"
)

plt.title("Average Training Saliency Map")
plt.axis("off")

save_figure("08_average_saliency_map.png")

np.save(
    OUTPUT_DIR / "average_train_saliency.npy",
    average_map
)


# ==========================================
# 10. COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("EDA VISUALIZATION COMPLETED")
print("=" * 60)

print("Total figures:", len(
    list(FIGURE_DIR.glob("*.png"))
))

print("Figures saved in:", FIGURE_DIR)
