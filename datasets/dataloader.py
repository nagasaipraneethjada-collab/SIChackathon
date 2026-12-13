
import logging

import torch
from torch.utils.data import DataLoader

from datasets.salicon import SALICONDataset


logger = logging.getLogger(__name__)


def create_salicon_dataloaders(
    batch_size=8,
    num_workers=0,
    seed=42,
    metadata_path=None
):

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if num_workers < 0:
        raise ValueError("Number of workers cannot be negative.")

    logger.info("Initializing SALICON DataLoaders")
    logger.info("Batch size: %d", batch_size)
    logger.info("Number of workers: %d", num_workers)
    logger.info("Random seed: %d", seed)

    # Initialize datasets
    train_dataset = SALICONDataset(
        split="train",
        metadata_path=metadata_path
    )

    val_dataset = SALICONDataset(
        split="val",
        metadata_path=metadata_path
    )

    # Reproducible training shuffle
    generator = torch.Generator()
    generator.manual_seed(seed)

    # Training DataLoader
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
        generator=generator
    )

    # Validation DataLoader
    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False
    )

    logger.info("Training samples: %d", len(train_dataset))
    logger.info("Validation samples: %d", len(val_dataset))

    logger.info("Training batches: %d", len(train_loader))
    logger.info("Validation batches: %d", len(val_loader))

    logger.info("DataLoaders initialized successfully")

    return train_loader, val_loader
