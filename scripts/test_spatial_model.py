
import sys
import time

from pathlib import Path

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.spatial_model import SpatialSaliencyModel
from datasets.dataloader import create_salicon_dataloaders


def synchronize(device):

    if device.type == "mps":
        torch.mps.synchronize()


def main():

    print("=" * 60)
    print("COMPLETE SPATIAL MODEL VERIFICATION")
    print("=" * 60)

    torch.manual_seed(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("Device:", device)

    model = SpatialSaliencyModel(
        pretrained=True
    ).to(device)

    encoder_params = sum(
        p.numel()
        for p in model.encoder.parameters()
    )

    decoder_params = sum(
        p.numel()
        for p in model.decoder.parameters()
    )

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print("\nMODEL STATISTICS")

    print(f"Encoder parameters: {encoder_params:,}")
    print(f"Decoder parameters: {decoder_params:,}")
    print(f"Total parameters: {total_params:,}")

    print(
        "FP32 parameter memory:",
        f"{total_params * 4 / 1024**2:.2f} MiB"
    )

    train_loader, _ = create_salicon_dataloaders(
        batch_size=8,
        num_workers=0,
        seed=42
    )

    batch = next(iter(train_loader))

    images = batch["image"].to(device)

    targets = batch["saliency"].to(device)

    # =====================================
    # Forward pass verification
    # =====================================

    model.eval()

    with torch.inference_mode():

        features = model.encode(images)

        predictions = model(images)

    print("\nTENSOR SHAPES")

    print("Input:", images.shape)
    print("Features:", features.shape)
    print("Predictions:", predictions.shape)
    print("Ground truth:", targets.shape)

    print("\nPREDICTION STATISTICS")

    print("Minimum:", predictions.min().item())
    print("Maximum:", predictions.max().item())
    print("Mean:", predictions.mean().item())
    print("Std:", predictions.std().item())

    assert features.shape == (8, 576, 6, 8)

    assert predictions.shape == targets.shape

    assert predictions.dtype == torch.float32

    assert torch.isfinite(predictions).all().item()

    assert predictions.min().item() >= 0

    assert predictions.max().item() <= 1

    print("\nForward pass: PASS")

    # =====================================
    # Batch-size-1 inference benchmark
    # =====================================

    single_image = images[:1]

    with torch.inference_mode():

        for _ in range(10):
            _ = model(single_image)

        synchronize(device)

        iterations = 50

        start = time.perf_counter()

        for _ in range(iterations):
            _ = model(single_image)

        synchronize(device)

        elapsed = time.perf_counter() - start

    latency = elapsed / iterations

    print("\nSINGLE IMAGE INFERENCE")

    print(f"Average latency: {latency * 1000:.2f} ms")

    print(f"Model-only FPS: {1 / latency:.2f}")

    # =====================================
    # Backward pass verification
    # =====================================

    model.train()

    model.zero_grad(set_to_none=True)

    predictions = model(images)

    # Temporary loss for gradient testing only
    loss = F.mse_loss(predictions, targets)

    loss.backward()

    synchronize(device)

    print("\nBACKWARD PASS")

    print("Temporary MSE loss:", loss.item())

    assert torch.isfinite(loss).item()

    for name, parameter in model.named_parameters():

        if parameter.requires_grad:

            assert parameter.grad is not None, (
                f"Missing gradient: {name}"
            )

            assert torch.isfinite(
                parameter.grad
            ).all().item(), (
                f"Invalid gradient: {name}"
            )

    print("Encoder gradients: PASS")

    print("Decoder gradients: PASS")

    if device.type == "mps":

        print(
            "MPS allocated memory:",
            f"{torch.mps.current_allocated_memory() / 1024**2:.2f} MiB"
        )

    print("\n" + "=" * 60)
    print("ALL SPATIAL MODEL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":

    main()
