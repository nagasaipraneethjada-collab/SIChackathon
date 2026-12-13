
from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/raw/SALICON"
OUTPUT_DIR = ROOT / "results/eda_salicon"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

records = []

print("=" * 60)
print("SALICON DATASET - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

for split in ["train", "val", "test"]:

    image_dir = DATA_DIR / "images" / split
    map_dir = DATA_DIR / "maps" / split
    fixation_dir = DATA_DIR / "fixations" / split

    images = {
        p.stem: p
        for p in image_dir.glob("*.jpg")
    }

    maps = {
        p.stem: p
        for p in map_dir.glob("*.png")
    }

    fixations = {
        p.stem: p
        for p in fixation_dir.glob("*.mat")
    }

    image_ids = set(images)
    map_ids = set(maps)
    fixation_ids = set(fixations)

    print(f"\n===== {split.upper()} =====")

    print("Total images:", len(images))
    print("Total maps:", len(maps))
    print("Total fixation files:", len(fixations))

    if split != "test":

        matched = image_ids & map_ids & fixation_ids

        print("Fully matched samples:", len(matched))
        print("Images without maps:", len(image_ids - map_ids))
        print("Maps without images:", len(map_ids - image_ids))

    else:
        matched = image_ids & fixation_ids

        print("Matched image-fixation filenames:", len(matched))
        print("Test saliency maps: Not available")

    print(
        "Images without fixation files:",
        len(image_ids - fixation_ids)
    )

    print(
        "Fixation files without images:",
        len(fixation_ids - image_ids)
    )

    for image_id in sorted(matched):

        records.append({
            "image_id": image_id,
            "split": split,
            "image_path": str(images[image_id].relative_to(ROOT)),
            "map_path": (
                str(maps[image_id].relative_to(ROOT))
                if image_id in maps else ""
            ),
            "fixation_path": str(
                fixations[image_id].relative_to(ROOT)
            )
        })

df = pd.DataFrame(records)

print("\n" + "=" * 60)
print("DATASET METADATA")
print("=" * 60)

print("\nDataFrame shape:", df.shape)

print("\nSplit distribution:")
print(df["split"].value_counts())

print("\nDuplicate image IDs:")
print(df["image_id"].duplicated().sum())

print("\nFirst five samples:")
print(df.head().to_string(index=False))

output_path = OUTPUT_DIR / "salicon_metadata.csv"

df.to_csv(output_path, index=False)

print("\nMetadata saved to:")
print(output_path)

print("\nDataset matching completed.")
