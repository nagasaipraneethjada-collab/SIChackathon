
import sys
import time
import logging
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.dataloader import create_salicon_dataloaders


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)

logger = logging.getLogger(__name__)


BATCH_SIZE = 8
NUM_WORKERS = 0
SEED = 42


def verify_batch(loader, split, device):

    print("\n" + "=" * 60)
    print(f"{split.upper()} BATCH VERIFICATION")
    print("=" * 60)

    # Measure first batch loading time
    start = time.perf_counter()

    batch = next(iter(loader))

    loading_time = time.perf_counter() - start

    images = batch["image"]
    saliency = batch["saliency"]
    image_ids = batch["image_id"]

    print("\nIMAGE BATCH")
    print("Shape:", images.shape)
    print("Dtype:", images.dtype)
    print("Device:", images.device)
    print("Minimum:", images.min().item())
    print("Maximum:", images.max().item())
    print("Mean:", images.mean().item())
    print("Std:", images.std().item())

    print("\nSALIENCY BATCH")
    print("Shape:", saliency.shape)
    print("Dtype:", saliency.dtype)
    print("Device:", saliency.device)
    print("Minimum:", saliency.min().item())
    print("Maximum:", saliency.max().item())
    print("Mean:", saliency.mean().item())
    print("Std:", saliency.std().item())

    print("\nIMAGE IDS")

    for index, image_id in enumerate(image_ids):
        print(f"{index + 1}. {image_id}")

    # Verify tensor dimensions
    assert images.shape == (BATCH_SIZE, 3, 192, 256)
    assert saliency.shape == (BATCH_SIZE, 1, 192, 256)

    # Verify data types
    assert images.dtype == torch.float32
    assert saliency.dtype == torch.float32

    # Verify numerical stability
    assert torch.isfinite(images).all()
    assert torch.isfinite(saliency).all()

    # Verify saliency range
    assert saliency.min() >= 0
    assert saliency.max() <= 1

    # Verify each saliency map is nonconstant
    assert (saliency.flatten(1).std(dim=1) > 0).all()

    # Verify image IDs
    assert len(image_ids) == BATCH_SIZE
    assert len(set(image_ids)) == BATCH_SIZE

    print("\nCPU batch verification: PASS")

    # Calculate tensor memory usage
    image_memory = (
        images.numel() * images.element_size()
    ) / (1024 ** 2)

    saliency_memory = (
        saliency.numel() * saliency.element_size()
    ) / (1024 ** 2)

    print("\nBATCH MEMORY")
    print(f"Images: {image_memory:.2f} MiB")
    print(f"Saliency maps: {saliency_memory:.2f} MiB")
    print(
        f"Total tensor memory: "
        f"{image_memory + saliency_memory:.2f} MiB"
    )

    print("\nGPU TRANSFER")

    if device.type == "mps":
        torch.mps.synchronize()

    start = time.perf_counter()

    images = images.to(device)
    saliency = saliency.to(device)

    if device.type == "mps":
        torch.mps.synchronize()

    transfer_time = time.perf_counter() - start

    print("Image device:", images.device)
    print("Saliency device:", saliency.device)

    assert images.device.type == device.type
    assert saliency.device.type == device.type

    # Verify a basic computation on the device
    result = images.square().mean()

    assert torch.isfinite(result).item()

    print("Device computation result:", result.item())

    print("\nPERFORMANCE")
    print(f"First batch loading time: {loading_time:.4f} s")
    print(f"Device transfer time: {transfer_time:.4f} s")
    print(
        f"First batch loading throughput: "
        f"{BATCH_SIZE / max(loading_time, 1e-9):.2f} images/s"
    )

    if device.type == "mps":
        print(
            "MPS allocated memory:",
            f"{torch.mps.current_allocated_memory() / 1024**2:.2f} MiB"
        )

    print(f"\n{split.upper()} VERIFICATION: PASS")


def main():

    print("=" * 60)
    print("SALICON DATALOADER AND DEVICE TEST")
    print("=" * 60)

    torch.manual_seed(SEED)

    print("PyTorch version:", torch.__version__)
    print("MPS built:", torch.backends.mps.is_built())
    print("MPS available:", torch.backends.mps.is_available())

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("Selected device:", device)

    if device.type != "mps":
        logger.warning("MPS unavailable. Running CPU fallback.")

    train_loader, val_loader = create_salicon_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        seed=SEED
    )

    print("\nDATASET SUMMARY")
    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    assert len(train_loader) == 1250
    assert len(val_loader) == 625

    verify_batch(train_loader, "train", device)
    verify_batch(val_loader, "val", device)

    print("\n" + "=" * 60)
    print("ALL DATALOADER AND DEVICE TESTS PASSED")
    print("Verified device:", device)
    print("=" * 60)


if __name__ == "__main__":

    try:
        main()

    except Exception:
        logger.exception("DataLoader verification failed")
        raise
