
import sys
import tempfile

from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


from training.train_spatial import (

    load_config,

    set_seed,

    get_device
)

from training.training_utils import (

    build_optimizer,

    build_scheduler,

    get_learning_rates,

    EarlyStopping,

    save_checkpoint,

    load_checkpoint
)

from models.spatial_model import (
    SpatialSaliencyModel
)


def main():

    config = load_config(
        ROOT / "configs/spatial.yaml"
    )

    set_seed(config["experiment"]["seed"])

    device = get_device(
        config["training"]["device"]
    )

    print("=" * 60)

    print("TRAINING UTILITIES VERIFICATION")

    print("=" * 60)

    print("Device:", device)

    model = SpatialSaliencyModel(
        pretrained=True
    ).to(device)

    # ==============================================
    # TEST 1: OPTIMIZER
    # ==============================================

    print("\nTEST 1: OPTIMIZER")

    optimizer = build_optimizer(
        model,
        config
    )

    learning_rates = get_learning_rates(
        optimizer
    )

    print("Optimizer:", type(optimizer).__name__)

    print("Learning rates:", learning_rates)

    assert learning_rates["encoder"] == 1e-5

    assert learning_rates["decoder"] == 1e-4

    parameter_count = sum(

        p.numel()

        for group in optimizer.param_groups

        for p in group["params"]
    )

    print(
        "Optimizer parameters:",
        parameter_count
    )

    assert parameter_count == 1014449

    print("PASS")

    # ==============================================
    # TEST 2: SCHEDULER
    # ==============================================

    print("\nTEST 2: LEARNING RATE SCHEDULER")

    scheduler = build_scheduler(
        optimizer,
        config
    )

    losses = [

        2.0,

        1.8,

        1.8,

        1.8,

        1.8
    ]

    for epoch, loss in enumerate(
        losses,
        start=1
    ):

        scheduler.step(loss)

        print(

            f"Epoch {epoch}: ",

            f"loss={loss:.4f}, ",

            get_learning_rates(optimizer)
        )

    learning_rates = get_learning_rates(
        optimizer
    )

    assert abs(

        learning_rates["encoder"] - 5e-6

    ) < 1e-12

    assert abs(

        learning_rates["decoder"] - 5e-5

    ) < 1e-12

    print("PASS")

    # ==============================================
    # TEST 3: EARLY STOPPING
    # ==============================================

    print("\nTEST 3: EARLY STOPPING")

    early_stopping = EarlyStopping(

        patience=5,

        min_delta=0.0001,

        enabled=True
    )

    losses = [

        2.0,

        1.8,

        1.8,

        1.8,

        1.8,

        1.8,

        1.8
    ]

    for epoch, loss in enumerate(
        losses,
        start=1
    ):

        improved, should_stop = (
            early_stopping.step(loss)
        )

        print(

            f"Epoch {epoch}: ",

            f"loss={loss:.4f}, ",

            f"improved={improved}, ",

            f"counter={early_stopping.counter}, ",

            f"stop={should_stop}"
        )

    assert early_stopping.should_stop

    assert early_stopping.counter == 5

    print("PASS")

    # ==============================================
    # TEST 4: CHECKPOINT SAVING AND LOADING
    # ==============================================

    print("\nTEST 4: CHECKPOINT SAVE AND LOAD")

    # Create real optimizer state with
    # one synthetic training update.

    model.train()

    images = torch.randn(
        2, 3, 192, 256,
        device=device
    )

    optimizer.zero_grad(set_to_none=True)

    prediction = model(images)

    loss = prediction.square().mean()

    loss.backward()

    optimizer.step()

    model.eval()

    with torch.inference_mode():

        original_output = model(images).cpu()

    generator = torch.Generator()

    generator.manual_seed(42)

    with tempfile.TemporaryDirectory() as directory:

        checkpoint_path = (

            Path(directory) / "test_checkpoint.pth"
        )

        save_checkpoint(

            path=checkpoint_path,

            model=model,

            optimizer=optimizer,

            scheduler=scheduler,

            early_stopping=early_stopping,

            epoch=7,

            best_val_loss=1.8,

            history=[{"epoch": 7, "val_loss": 1.8}],

            config=config,

            train_generator=generator
        )

        assert checkpoint_path.exists()

        print(

            "Checkpoint size:",

            f"{checkpoint_path.stat().st_size / 1024**2:.2f} MiB"
        )

        restored_model = SpatialSaliencyModel(

            pretrained=False

        ).to(device)

        restored_optimizer = build_optimizer(

            restored_model,

            config
        )

        restored_scheduler = build_scheduler(

            restored_optimizer,

            config
        )

        restored_early_stopping = EarlyStopping()

        restored_generator = torch.Generator()

        checkpoint = load_checkpoint(

            path=checkpoint_path,

            model=restored_model,

            optimizer=restored_optimizer,

            scheduler=restored_scheduler,

            early_stopping=restored_early_stopping,

            train_generator=restored_generator,

            restore_rng=True
        )

        restored_model.eval()

        with torch.inference_mode():

            restored_output = (
                restored_model(images).cpu()
            )

        difference = (

            original_output - restored_output

        ).abs().max().item()

        print("Restored epoch:", checkpoint["epoch"])

        print(

            "Restored best loss:",

            checkpoint["best_val_loss"]
        )

        print(

            "Maximum prediction difference:",

            difference
        )

        assert checkpoint["epoch"] == 7

        assert checkpoint["best_val_loss"] == 1.8

        assert difference < 1e-6

        assert get_learning_rates(

            restored_optimizer

        ) == get_learning_rates(optimizer)

        assert restored_early_stopping.counter == 5

        assert restored_scheduler.state_dict() == (
            scheduler.state_dict()
        )

        assert len(restored_optimizer.state) == (
            len(optimizer.state)
        )

        assert torch.equal(

            generator.get_state(),

            restored_generator.get_state()
        )

        print("Model weights: PASS")

        print("Optimizer restoration: PASS")

        print("Scheduler restoration: PASS")

        print("Early stopping restoration: PASS")

        print("DataLoader generator restoration: PASS")

    print("\n" + "=" * 60)

    print("ALL TRAINING UTILITIES TESTS PASSED")

    print("=" * 60)


if __name__ == "__main__":

    main()
