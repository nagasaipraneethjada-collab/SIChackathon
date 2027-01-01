
from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader


class DAVISDataset(Dataset):

    def __init__(self, root, split="train", image_size=224):

        self.root = Path(root)
        self.split = split
        self.image_size = image_size

        self.image_dir = (
            self.root / "JPEGImages" / "Full-Resolution"
        )

        self.mask_dir = (
            self.root / "Annotations" / "Full-Resolution"
        )

        split_file = (
            self.root / "ImageSets" / "2017"
            / f"{split}.txt"
        )

        if not split_file.exists():
            raise FileNotFoundError(split_file)

        # Read video sequence names
        with open(split_file, "r") as f:
            self.sequences = [
                line.strip()
                for line in f
                if line.strip()
            ]

        self.samples = []

        # Collect matching image and mask paths
        for sequence in self.sequences:

            image_folder = self.image_dir / sequence
            mask_folder = self.mask_dir / sequence

            if not image_folder.is_dir():
                raise FileNotFoundError(image_folder)

            if not mask_folder.is_dir():
                raise FileNotFoundError(mask_folder)

            for image_path in sorted(
                image_folder.glob("*.jpg")
            ):

                mask_path = (
                    mask_folder / f"{image_path.stem}.png"
                )

                if mask_path.exists():
                    self.samples.append(
                        (image_path, mask_path)
                    )

        if not self.samples:
            raise RuntimeError("No matching samples found")

        print(f"Split: {split}")
        print(f"Video sequences: {len(self.sequences)}")
        print(f"Total samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, mask_path = self.samples[index]

        # Load RGB image
        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Cannot read {image_path}")

        image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        # Load indexed segmentation mask
        mask = np.array(Image.open(mask_path))

        # Resize image and mask
        size = (self.image_size, self.image_size)

        image = cv2.resize(
            image,
            size,
            interpolation=cv2.INTER_AREA
        )

        mask = cv2.resize(
            mask,
            size,
            interpolation=cv2.INTER_NEAREST
        )

        # Ignore void pixels
        valid = (mask != 255).astype(np.uint8)

        # Convert object labels to binary foreground
        binary_mask = (
            (mask > 0) & (mask != 255)
        ).astype(np.uint8)

        # Extract foreground boundaries
        kernel = np.ones((3, 3), np.uint8)

        boundary = cv2.morphologyEx(
            binary_mask,
            cv2.MORPH_GRADIENT,
            kernel
        )

        # Ignore boundaries near void regions
        void_region = cv2.dilate(
            (mask == 255).astype(np.uint8),
            kernel
        )

        boundary[void_region > 0] = 0

        boundary_valid = (
            void_region == 0
        ).astype(np.uint8)

        # Normalize RGB image to [0, 1]
        image = image.astype(np.float32) / 255.0

        # Convert image from HWC to CHW
        image = torch.from_numpy(
            image
        ).permute(2, 0, 1).contiguous()

        # Convert masks to tensors
        binary_mask = torch.from_numpy(
            binary_mask.astype(np.float32)
        ).unsqueeze(0)

        boundary = torch.from_numpy(
            boundary.astype(np.float32)
        ).unsqueeze(0)

        valid = torch.from_numpy(
            valid.astype(np.float32)
        ).unsqueeze(0)

        boundary_valid = torch.from_numpy(
            boundary_valid.astype(np.float32)
        ).unsqueeze(0)

        return {
            "image": image,
            "mask": binary_mask,
            "boundary": boundary,
            "valid": valid,
            "boundary_valid": boundary_valid
        }


# Test dataset loader
if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parents[1]

    DATASET_PATH = ROOT / "data" / "DAVIS"

    print("\nLoading training dataset...")

    train_dataset = DAVISDataset(
        root=DATASET_PATH,
        split="train",
        image_size=224
    )

    print("\nLoading validation dataset...")

    val_dataset = DAVISDataset(
        root=DATASET_PATH,
        split="val",
        image_size=224
    )

    # Create DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0
    )

    # Test one batch
    batch = next(iter(train_loader))

    print("\nBatch verification:")

    for key, value in batch.items():
        print(f"{key}: {value.shape}")

    print("\nImage range:",
          batch["image"].min().item(),
          batch["image"].max().item())

    print("Mask values:",
          torch.unique(batch["mask"]))

    print("Boundary values:",
          torch.unique(batch["boundary"]))

    print("\nDAVIS DataLoader working successfully!")
