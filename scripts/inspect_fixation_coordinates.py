
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.io import loadmat
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

FIXATION_ROOT = ROOT / "data/raw/SALICON/fixations"

OUTPUT_DIR = ROOT / "results/eda_salicon"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def analyze_file(path, split):

    data = loadmat(
        path,
        squeeze_me=True,
        struct_as_record=False
    )

    resolution = np.asarray(
        data["resolution"]
    ).reshape(-1)

    height = int(resolution[0])
    width = int(resolution[1])

    gaze = np.atleast_1d(
        data.get("gaze", [])
    ).flatten()

    all_fixations = []

    empty_participants = 0

    for participant in gaze:

        points = np.asarray(
            getattr(participant, "fixations", []),
            dtype=np.float64
        )

        if points.size == 0:

            empty_participants += 1

            continue

        if points.ndim == 1 and points.size == 2:

            points = points.reshape(1, 2)

        if points.ndim != 2 or points.shape[1] != 2:

            raise ValueError(
                f"Unexpected fixation shape: {points.shape}"
            )

        all_fixations.append(points)

    if all_fixations:

        points = np.concatenate(
            all_fixations,
            axis=0
        )

    else:

        points = np.empty((0, 2))

    finite_mask = np.isfinite(points).all(axis=1)

    invalid_count = int((~finite_mask).sum())

    points = points[finite_mask]

    x = points[:, 0]
    y = points[:, 1]

    # Check both possible indexing conventions

    valid_zero_based = (
        (x >= 0)
        & (x < width)
        & (y >= 0)
        & (y < height)
    )

    valid_one_based = (
        (x >= 1)
        & (x <= width)
        & (y >= 1)
        & (y <= height)
    )

    # Check reversed coordinate ordering

    valid_reversed = (
        (x >= 0)
        & (x < height)
        & (y >= 0)
        & (y < width)
    )

    fractional = (
        np.abs(points - np.round(points)) > 1e-6
    ).any(axis=1)

    unique_count = len(
        np.unique(points, axis=0)
    )

    return {

        "image_id": path.stem,

        "split": split,

        "height": height,

        "width": width,

        "participants": len(gaze),

        "empty_participants": empty_participants,

        "total_fixations": len(points),

        "unique_fixations": unique_count,

        "duplicate_fixations": len(points) - unique_count,

        "nonfinite_fixations": invalid_count,

        "x_min": float(x.min()) if len(x) else np.nan,

        "x_max": float(x.max()) if len(x) else np.nan,

        "y_min": float(y.min()) if len(y) else np.nan,

        "y_max": float(y.max()) if len(y) else np.nan,

        "x_equals_zero": int((x == 0).sum()),

        "y_equals_zero": int((y == 0).sum()),

        "x_equals_width": int((x == width).sum()),

        "y_equals_height": int((y == height).sum()),

        "fractional_fixations": int(fractional.sum()),

        "invalid_zero_based": int(
            (~valid_zero_based).sum()
        ),

        "invalid_one_based": int(
            (~valid_one_based).sum()
        ),

        "invalid_reversed": int(
            (~valid_reversed).sum()
        )
    }


def main():

    print("=" * 60)
    print("SALICON FIXATION COORDINATE ANALYSIS")
    print("=" * 60)

    records = []

    errors = []

    for split in ["train", "val"]:

        files = sorted(
            (FIXATION_ROOT / split).glob("*.mat")
        )

        expected = 10000 if split == "train" else 5000

        print(f"\n{split.upper()} files: {len(files)}")

        if len(files) != expected:

            raise RuntimeError(
                f"Expected {expected} files, "
                f"found {len(files)}"
            )

        for path in tqdm(
            files,
            desc=f"Analyzing {split}"
        ):

            try:

                records.append(
                    analyze_file(path, split)
                )

            except Exception as error:

                errors.append({
                    "file": str(path),
                    "error": str(error)
                })

    df = pd.DataFrame(records)

    df.to_csv(
        OUTPUT_DIR / "fixation_statistics.csv",
        index=False
    )

    pd.DataFrame(
        errors,
        columns=["file", "error"]
    ).to_csv(
        OUTPUT_DIR / "fixation_errors.csv",
        index=False
    )

    if df.empty:

        raise RuntimeError(
            "No fixation files successfully analyzed."
        )

    for split in ["train", "val"]:

        subset = df[df["split"] == split]

        print("\n" + "=" * 60)
        print(f"{split.upper()} FIXATION SUMMARY")
        print("=" * 60)

        print("Files analyzed:", len(subset))

        print(
            "Empty fixation files:",
            (subset["total_fixations"] == 0).sum()
        )

        print(
            "Total participants:",
            subset["participants"].sum()
        )

        print(
            "Mean participants per image:",
            subset["participants"].mean()
        )

        print(
            "Total fixations:",
            subset["total_fixations"].sum()
        )

        print(
            "Mean fixations per image:",
            subset["total_fixations"].mean()
        )

        print(
            "Duplicate fixations:",
            subset["duplicate_fixations"].sum()
        )

        print(
            "Nonfinite fixations:",
            subset["nonfinite_fixations"].sum()
        )

        print("\nCOORDINATE RANGES")

        print("X minimum:", subset["x_min"].min())

        print("X maximum:", subset["x_max"].max())

        print("Y minimum:", subset["y_min"].min())

        print("Y maximum:", subset["y_max"].max())

        print("\nINDEXING ANALYSIS")

        columns = [

            "x_equals_zero",

            "y_equals_zero",

            "x_equals_width",

            "y_equals_height",

            "fractional_fixations",

            "invalid_zero_based",

            "invalid_one_based",

            "invalid_reversed"
        ]

        for column in columns:

            print(
                f"{column}:",
                subset[column].sum()
            )

        print("\nFIXATIONS PER IMAGE")

        print(
            subset["total_fixations"].describe()
        )

    print("\n" + "=" * 60)

    print("Successfully analyzed:", len(df))

    print("Files with errors:", len(errors))

    print(
        "Statistics saved to:",
        OUTPUT_DIR / "fixation_statistics.csv"
    )

    print(
        "Errors saved to:",
        OUTPUT_DIR / "fixation_errors.csv"
    )

    print("=" * 60)

    if errors:

        raise RuntimeError(
            "Some fixation files could not be analyzed."
        )


if __name__ == "__main__":

    main()
