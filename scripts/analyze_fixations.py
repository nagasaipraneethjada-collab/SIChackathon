
from pathlib import Path
from scipy.io import loadmat
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

FIXATION_DIR = (
    ROOT / "data/raw/SALICON/fixations"
)

print("=" * 60)
print("SALICON - FIXATION ANNOTATION ANALYSIS")
print("=" * 60)

for split in ["train", "val", "test"]:

    files = sorted(
        (FIXATION_DIR / split).glob("*.mat")
    )

    print(f"\n===== {split.upper()} =====")
    print("Total MAT files:", len(files))

    if not files:
        continue

    sample = files[0]

    print("Sample file:", sample.name)
    print("File size:", sample.stat().st_size, "bytes")

    data = loadmat(
        sample,
        squeeze_me=True,
        struct_as_record=False
    )

    keys = [
        key for key in data
        if not key.startswith("__")
    ]

    print("Available keys:", keys)

    for key in keys:

        value = data[key]

        print(f"\nKey: {key}")
        print("Type:", type(value))

        if isinstance(value, np.ndarray):

            print("Shape:", value.shape)
            print("Data type:", value.dtype)

            if value.dtype == object:

                print("Number of elements:", value.size)

                if value.size > 0:

                    first = value.flat[0]

                    print("First element type:", type(first))

                    if hasattr(first, "_fieldnames"):

                        print(
                            "Structure fields:",
                            first._fieldnames
                        )

                        for field in first._fieldnames:

                            field_value = getattr(first, field)

                            print(
                                f"  {field}:",
                                type(field_value),
                                "shape:",
                                np.shape(field_value)
                            )

            else:

                print(
                    "Preview:",
                    value.flatten()[:10]
                )

        elif hasattr(value, "_fieldnames"):

            print("Structure fields:", value._fieldnames)

        else:

            print("Value:", value)

print("\nFixation inspection completed.")
