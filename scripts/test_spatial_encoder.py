
import sys
import time

from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.spatial import SpatialEncoder
from datasets.dataloader import create_salicon_dataloaders


def synchronize(device):

    if device.type == "mps":
        torch.mps.synchronize()


def main():

    print("=" * 60)
    print("SPATIAL ENCODER VERIFICATION")
    print("=" * 60)

    torch.manual_seed(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("Device:", device)

    # Initialize encoder
    encoder = SpatialEncoder(
        pretrained=True
    ).to(device)

    encoder.eval()

    # Parameter statistics
    total_params = sum(
        p.numel()
        for p in encoder.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in encoder.parameters()
        if p.requires_grad
    )

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in encoder.parameters()
    )

    print("\nENCODER STATISTICS")
    print("Total parameters:", f"{total_params:,}")
    print("Trainable parameters:", f"{trainable_params:,}")
    print("Output channels:", encoder.out_channels)
    print("Output stride:", encoder.output_stride)

    print(
        "Parameter memory:",
        f"{parameter_bytes / 1024**2:.2f} MiB"
    )

    # Load real SALICON batch
    train_loader, _ = create_salicon_dataloaders(
        batch_size=8,
        num_workers=0,
        seed=42
    )

    batch = next(iter(train_loader))

    images = batch["image"].to(device)

    print("\nINPUT BATCH")
    print("Shape:", images.shape)
    print("Dtype:", images.dtype)
    print("Device:", images.device)

    # Forward pass
    with torch.inference_mode():

        # Warm-up
        for _ in range(5):
            _ = encoder(images)

        synchronize(device)

        # Measure repeated forward passes
        iterations = 20

        start = time.perf_counter()

        for _ in range(iterations):

            features = encoder(images)

        synchronize(device)

        elapsed = time.perf_counter() - start

    latency = elapsed / iterations

    print("\nENCODER OUTPUT")
    print("Shape:", features.shape)
    print("Dtype:", features.dtype)
    print("Device:", features.device)
    print("Minimum:", features.min().item())
    print("Maximum:", features.max().item())
    print("Mean:", features.mean().item())
    print("Std:", features.std().item())

    # Verify output
    assert features.shape == (8, 576, 6, 8)

    assert features.dtype == torch.float32

    assert torch.isfinite(features).all().item()

    assert features.std().item() > 0

    print("\nFEATURE VERIFICATION: PASS")

    # Feature tensor memory
    feature_memory = (
        features.numel()
        * features.element_size()
    ) / 1024**2

    print(
        "Feature tensor memory:",
        f"{feature_memory:.4f} MiB"
    )

    # Performance
    print("\nENCODER PERFORMANCE")

    print(
        "Average batch latency:",
        f"{latency * 1000:.2f} ms"
    )

    print(
        "Batch throughput:",
        f"{images.shape[0] / latency:.2f} images/s"
    )

    if device.type == "mps":

        print(
            "MPS allocated memory:",
            f"{torch.mps.current_allocated_memory() / 1024**2:.2f} MiB"
        )

    # Verify freezing
    encoder.freeze()

    frozen_trainable = sum(
        p.numel()
        for p in encoder.parameters()
        if p.requires_grad
    )

    assert frozen_trainable == 0

    print("\nEncoder freeze test: PASS")

    # Verify unfreezing
    encoder.unfreeze()

    unfrozen_trainable = sum(
        p.numel()
        for p in encoder.parameters()
        if p.requires_grad
    )

    assert unfrozen_trainable == total_params

    print("Encoder unfreeze test: PASS")

    print("\n" + "=" * 60)
    print("ALL SPATIAL ENCODER TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
