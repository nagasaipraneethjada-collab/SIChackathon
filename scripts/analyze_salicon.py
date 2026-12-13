
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import pandas as pd
import numpy as np

# Project paths
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results/eda_salicon"

METADATA_PATH = OUTPUT_DIR / "salicon_metadata.csv"

df = pd.read_csv(METADATA_PATH)

records = []
errors = []

print("=" * 60)
print("SALICON - IMAGE AND SALIENCY MAP ANALYSIS")
print("=" * 60)

for row in tqdm(
    df.itertuples(index=False),
    total=len(df),
    desc="Analyzing samples"
):

    try:

        # Read original image
        with Image.open(ROOT / row.image_path) as img:

            img.load()

            width, height = img.size
            image_mode = img.mode
            channels = len(img.getbands())

        record = {
            "image_id": row.image_id,
            "split": row.split,
            "width": width,
            "height": height,
            "aspect_ratio": width / height,
            "image_mode": image_mode,
            "channels": channels
        }

        # Analyze saliency maps for train and validation
        if pd.notna(row.map_path):

            with Image.open(ROOT / row.map_path) as sal:

                map_width, map_height = sal.size
                map_mode = sal.mode

                sal_array = np.asarray(
                    sal.convert("L"),
                    dtype=np.float32
                )

            record.update({
                "map_width": map_width,
                "map_height": map_height,
                "map_mode": map_mode,

                "dimension_match": (
                    width == map_width
                    and height == map_height
                ),

                "map_min": float(sal_array.min()),
                "map_max": float(sal_array.max()),
                "map_mean": float(sal_array.mean()),
                "map_std": float(sal_array.std()),

                "nonzero_ratio": float(
                    np.count_nonzero(sal_array)
                    / sal_array.size
                ),

                "empty_map": bool(
                    np.all(sal_array == 0)
                ),

                "constant_map": bool(
                    sal_array.min() == sal_array.max()
                )
            })

        records.append(record)

    except Exception as e:

        errors.append({
            "image_id": row.image_id,
            "split": row.split,
            "error": str(e)
        })


stats = pd.DataFrame(records)

print("\n" + "=" * 60)
print("IMAGE DIMENSION STATISTICS")
print("=" * 60)

print(
    stats[
        ["width", "height", "aspect_ratio"]
    ].describe().to_string()
)

print("\nMost common image resolutions:")

print(
    stats.groupby(["width", "height"])
    .size()
    .sort_values(ascending=False)
    .head(10)
)

print("\nImage modes:")

print(stats["image_mode"].value_counts())

print("\nImage channels:")

print(stats["channels"].value_counts())

print("\n" + "=" * 60)
print("SALIENCY MAP STATISTICS")
print("=" * 60)

annotated = stats[
    stats["split"].isin(["train", "val"])
].copy()

print("\nMap dimensions:")

print(
    annotated.groupby(["map_width", "map_height"])
    .size()
    .sort_values(ascending=False)
    .head(10)
)

print("\nMap modes:")

print(annotated["map_mode"].value_counts())

print("\nImage-map dimension matching:")

print(annotated["dimension_match"].value_counts())

print("\nSaliency intensity statistics:")

print(
    annotated[
        [
            "map_min",
            "map_max",
            "map_mean",
            "map_std",
            "nonzero_ratio"
        ]
    ].describe().to_string()
)

print("\nEmpty maps:")

print(annotated["empty_map"].sum())

print("\nConstant maps:")

print(annotated["constant_map"].sum())

print("\n" + "=" * 60)
print("DATA QUALITY REPORT")
print("=" * 60)

print("Total samples:", len(df))
print("Successfully analyzed:", len(stats))
print("Errors:", len(errors))

# Save results
stats.to_csv(
    OUTPUT_DIR / "salicon_statistics.csv",
    index=False
)

pd.DataFrame(
    errors,
    columns=["image_id", "split", "error"]
).to_csv(
    OUTPUT_DIR / "salicon_errors.csv",
    index=False
)

print("\nStatistics saved successfully.")
print("Output directory:", OUTPUT_DIR)

print("\nAnalysis completed.")
