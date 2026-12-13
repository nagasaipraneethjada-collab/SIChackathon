
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.losses import SaliencyLoss
from models.spatial_model import SpatialSaliencyModel
from datasets.dataloader import create_salicon_dataloaders


def print_components(name, components):

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    for key, value in components.items():

        print(f"{key}: {value.item():.6f}")


def main():

    torch.manual_seed(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("SALIENCY LOSS VERIFICATION")
    print("=" * 60)

    print("Device:", device)

    criterion = SaliencyLoss(
        kl_weight=1.0,
        cc_weight=1.0,
        mse_weight=0.5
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
    # TEST 1: Perfect prediction
    # =====================================

    perfect = targets.clone()

    perfect_loss, components = criterion(
        perfect, targets
    )

    print_components(
        "TEST 1: PERFECT PREDICTION",
        components
    )

    assert abs(perfect_loss.item()) < 1e-4

    print("PASS")

    # =====================================
    # TEST 2: Random prediction
    # =====================================

    random_prediction = torch.rand_like(targets)

    random_loss, components = criterion(
        random_prediction, targets
    )

    print_components(
        "TEST 2: RANDOM PREDICTION",
        components
    )

    assert torch.isfinite(random_loss).item()

    assert random_loss.item() > perfect_loss.item()

    print("PASS")

    # =====================================
    # TEST 3: Uniform prediction
    # =====================================

    uniform_prediction = torch.full_like(
        targets, 0.5
    )

    uniform_loss, components = criterion(
        uniform_prediction, targets
    )

    print_components(
        "TEST 3: UNIFORM PREDICTION",
        components
    )

    assert torch.isfinite(uniform_loss).item()

    assert abs(
        components["cc_score"].item()
    ) < 1e-4

    print("PASS")

    # =====================================
    # TEST 4: Inverted prediction
    # =====================================

    inverted_prediction = 1.0 - targets

    inverted_loss, components = criterion(
        inverted_prediction, targets
    )

    print_components(
        "TEST 4: INVERTED PREDICTION",
        components
    )

    assert torch.isfinite(inverted_loss).item()

    assert components["cc_score"].item() < -0.99

    print("PASS")

    # =====================================
    # TEST 5: Actual model prediction
    # =====================================

    model = SpatialSaliencyModel(
        pretrained=True
    ).to(device)

    model.train()

    model.zero_grad(set_to_none=True)

    predictions = model(images)

    model_loss, components = criterion(
        predictions, targets
    )

    print_components(
        "TEST 5: ACTUAL MODEL PREDICTION",
        components
    )

    assert torch.isfinite(model_loss).item()

    model_loss.backward()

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

    print("\n" + "=" * 60)
    print("ALL SALIENCY LOSS TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
