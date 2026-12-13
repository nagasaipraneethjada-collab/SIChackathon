
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.saliency_metrics import (
    compute_saliency_metrics
)

from datasets.dataloader import (
    create_salicon_dataloaders
)

from models.spatial_model import (
    SpatialSaliencyModel
)


def print_metrics(name, metrics):

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    for key, value in metrics.items():

        print(f"{key.upper()}: {value.item():.6f}")


def main():

    torch.manual_seed(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("SALIENCY EVALUATION METRICS TEST")
    print("=" * 60)

    print("Device:", device)

    _, val_loader = create_salicon_dataloaders(
        batch_size=8,
        num_workers=0,
        seed=42
    )

    batch = next(iter(val_loader))

    images = batch["image"].to(device)

    targets = batch["saliency"].to(device)

    # TEST 1: Perfect prediction

    perfect_metrics = compute_saliency_metrics(
        targets.clone(), targets
    )

    print_metrics(
        "TEST 1: PERFECT PREDICTION",
        perfect_metrics
    )

    assert abs(
        perfect_metrics["cc"].item() - 1
    ) < 1e-5

    assert abs(
        perfect_metrics["sim"].item() - 1
    ) < 1e-5

    assert perfect_metrics["kl"].item() < 1e-5

    assert perfect_metrics["mse"].item() < 1e-5

    print("PASS")

    # TEST 2: Random prediction

    random_prediction = torch.rand_like(targets)

    random_metrics = compute_saliency_metrics(
        random_prediction, targets
    )

    print_metrics(
        "TEST 2: RANDOM PREDICTION",
        random_metrics
    )

    assert all(
        torch.isfinite(v).item()
        for v in random_metrics.values()
    )

    assert random_metrics["sim"].item() < 1

    assert random_metrics["kl"].item() > 0

    print("PASS")

    # TEST 3: Uniform prediction

    uniform_prediction = torch.full_like(
        targets, 0.5
    )

    uniform_metrics = compute_saliency_metrics(
        uniform_prediction, targets
    )

    print_metrics(
        "TEST 3: UNIFORM PREDICTION",
        uniform_metrics
    )

    assert abs(
        uniform_metrics["cc"].item()
    ) < 1e-5

    assert all(
        torch.isfinite(v).item()
        for v in uniform_metrics.values()
    )

    print("PASS")

    # TEST 4: Inverted prediction

    inverted_prediction = 1.0 - targets

    inverted_metrics = compute_saliency_metrics(
        inverted_prediction, targets
    )

    print_metrics(
        "TEST 4: INVERTED PREDICTION",
        inverted_metrics
    )

    assert inverted_metrics["cc"].item() < -0.99

    print("PASS")

    # TEST 5: Actual untrained model

    model = SpatialSaliencyModel(
        pretrained=True
    ).to(device)

    model.eval()

    with torch.inference_mode():

        predictions = model(images)

    model_metrics = compute_saliency_metrics(
        predictions, targets
    )

    print_metrics(
        "TEST 5: UNTRAINED MODEL",
        model_metrics
    )

    assert all(
        torch.isfinite(v).item()
        for v in model_metrics.values()
    )

    print("PASS")

    # TEST 6: Individual image metrics

    individual_metrics = compute_saliency_metrics(
        predictions,
        targets,
        reduction="none"
    )

    print("\n" + "=" * 50)
    print("TEST 6: PER-IMAGE METRICS")
    print("=" * 50)

    for key, value in individual_metrics.items():

        print(
            f"{key.upper()} shape:",
            value.shape
        )

        assert value.shape == (8,)

        assert torch.isfinite(value).all().item()

        assert torch.allclose(
            value.mean(),
            model_metrics[key],
            atol=1e-6
        )

    print("PASS")

    print("\n" + "=" * 60)
    print("ALL SALIENCY METRIC TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
