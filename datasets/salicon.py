
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from utils.preprocessing import (
    preprocess_image,
    preprocess_saliency
)


ROOT = Path(__file__).resolve().parents[1]


class SALICONDataset(Dataset):

    def __init__(
        self,
        split="train",
        metadata_path=None
    ):

        if split not in ["train", "val"]:
            raise ValueError(
                "Supported splits are 'train' and 'val'."
            )

        self.split = split

        if metadata_path is None:

            metadata_path = (
                ROOT
                / "results/eda_salicon"
                / "salicon_metadata.csv"
            )

        metadata_path = Path(metadata_path)

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata not found: {metadata_path}"
            )

        metadata = pd.read_csv(metadata_path)

        self.samples = metadata[
            metadata["split"] == split
        ].copy()

        self.samples = self.samples.reset_index(
            drop=True
        )

        if len(self.samples) == 0:
            raise ValueError(
                f"No samples found for split: {split}"
            )

        if self.samples["map_path"].isna().any():
            raise ValueError(
                f"Missing saliency maps in {split}"
            )

        print(
            f"SALICON {split}: "
            f"{len(self.samples)} samples"
        )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        row = self.samples.iloc[index]

        image_path = ROOT / row["image_path"]
        map_path = ROOT / row["map_path"]

        # Load and preprocess RGB image
        with Image.open(image_path) as image:

            image_tensor = preprocess_image(image)

        # Load and preprocess saliency map
        with Image.open(map_path) as saliency:

            map_tensor = preprocess_saliency(saliency)

        return {
            "image": image_tensor,
            "saliency": map_tensor,
            "image_id": row["image_id"]
        }
