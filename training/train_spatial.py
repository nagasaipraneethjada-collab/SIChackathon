import argparse
import math
import sys
import time
import random

from pathlib import Path

import pandas as pd
import numpy as np
import torch
import yaml

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


from datasets.dataloader import (
    create_salicon_dataloaders
)

from models.spatial_model import (
    SpatialSaliencyModel
)

from training.losses import SaliencyLoss

from evaluation.saliency_metrics import (
    compute_saliency_metrics
)

from training.training_utils import (
    build_optimizer,
    build_scheduler,
    get_learning_rates,
    EarlyStopping,
    save_checkpoint,
    load_checkpoint
)


# ==================================================
# CONFIGURATION
# ==================================================

def load_config(config_path):

    with open(config_path, "r") as file:

        config = yaml.safe_load(file)

    return config


# ==================================================
# REPRODUCIBILITY
# ==================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ==================================================
# DEVICE SELECTION
# ==================================================

def get_device(requested_device="auto"):

    if requested_device == "auto":

        if torch.cuda.is_available():

            return torch.device("cuda")

        if torch.backends.mps.is_available():

            return torch.device("mps")

        return torch.device("cpu")

    device = torch.device(requested_device)

    if device.type == "cuda":

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA is not available."
            )

    if device.type == "mps":

        if not torch.backends.mps.is_available():

            raise RuntimeError(
                "MPS is not available."
            )

    return device


# ==================================================
# METRIC ACCUMULATION
# ==================================================

class AverageMeter:

    def __init__(self):

        self.reset()

    def reset(self):

        self.total = 0.0

        self.count = 0

    def update(self, value, count=1):

        self.total += float(value) * count

        self.count += count

    @property
    def average(self):

        if self.count == 0:

            return 0.0

        return self.total / self.count


# ==================================================
# TRAINING FUNCTION
# ==================================================

def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    epoch,
    gradient_clip=1.0,
    max_batches=None,
    log_interval=50
):

    model.train()

    # Keep encoder BatchNorm statistics fixed
    # if the encoder is frozen.

    if not any(
        p.requires_grad
        for p in model.encoder.parameters()
    ):

        model.encoder.eval()

    meters = {

        "loss": AverageMeter(),

        "kl": AverageMeter(),

        "cc_loss": AverageMeter(),

        "cc": AverageMeter(),

        "mse": AverageMeter()
    }

    start_time = time.perf_counter()

    total_batches = len(dataloader)

    if max_batches is not None:

        total_batches = min(
            total_batches,
            max_batches
        )

    progress = tqdm(
        dataloader,
        total=total_batches,
        desc=f"Train Epoch {epoch}",
        unit="batch"
    )

    processed_batches = 0

    processed_images = 0

    for batch_index, batch in enumerate(
        progress,
        start=1
    ):

        images = batch["image"].to(device)

        targets = batch["saliency"].to(device)

        batch_size = images.shape[0]

        # Clear previous gradients

        optimizer.zero_grad(set_to_none=True)

        # Forward propagation

        predictions = model(images)

        # Calculate combined saliency loss

        loss, components = criterion(
            predictions,
            targets
        )

        # Check for numerical instability

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                f"Non-finite loss at epoch {epoch}, "
                f"batch {batch_index}"
            )

        # Backward propagation

        loss.backward()

        # Prevent excessively large gradients

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=gradient_clip,
            error_if_nonfinite=True
        )

        # Update model parameters

        optimizer.step()

        # Accumulate sample-weighted metrics

        meters["loss"].update(
            loss.detach().item(),
            batch_size
        )

        meters["kl"].update(
            components["kl"].item(),
            batch_size
        )

        meters["cc_loss"].update(
            components["cc_loss"].item(),
            batch_size
        )

        meters["cc"].update(
            components["cc_score"].item(),
            batch_size
        )

        meters["mse"].update(
            components["mse"].item(),
            batch_size
        )

        processed_batches += 1

        processed_images += batch_size

        if (
            batch_index % log_interval == 0
            or batch_index == 1
            or batch_index == total_batches
        ):

            progress.set_postfix({

                "loss": (
                    f"{meters['loss'].average:.4f}"
                ),

                "cc": (
                    f"{meters['cc'].average:.4f}"
                )
            })

        if (
            max_batches is not None
            and processed_batches >= max_batches
        ):

            break

    progress.close()

    if device.type == "mps":

        torch.mps.synchronize()

    elif device.type == "cuda":

        torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - start_time

    results = {

        name: meter.average

        for name, meter in meters.items()
    }

    results["time"] = elapsed

    results["batches"] = processed_batches

    results["images"] = processed_images

    results["images_per_second"] = (
        processed_images / max(elapsed, 1e-8)
    )

    return results


# ==================================================
# VALIDATION FUNCTION
# ==================================================

@torch.inference_mode()
def validate_one_epoch(
    model,
    dataloader,
    criterion,
    device,
    epoch,
    max_batches=None,
    log_interval=50
):

    model.eval()

    meters = {

        "loss": AverageMeter(),

        "cc": AverageMeter(),

        "sim": AverageMeter(),

        "kl": AverageMeter(),

        "mse": AverageMeter()
    }

    start_time = time.perf_counter()

    total_batches = len(dataloader)

    if max_batches is not None:

        total_batches = min(
            total_batches,
            max_batches
        )

    progress = tqdm(
        dataloader,
        total=total_batches,
        desc=f"Validation Epoch {epoch}",
        unit="batch"
    )

    processed_batches = 0

    processed_images = 0

    for batch_index, batch in enumerate(
        progress,
        start=1
    ):

        images = batch["image"].to(device)

        targets = batch["saliency"].to(device)

        batch_size = images.shape[0]

        # Forward propagation only

        predictions = model(images)

        # Calculate validation loss

        loss, _ = criterion(
            predictions,
            targets
        )

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                f"Non-finite validation loss "
                f"at batch {batch_index}"
            )

        # Calculate map-based metrics

        metrics = compute_saliency_metrics(
            predictions,
            targets,
            reduction="mean"
        )

        meters["loss"].update(
            loss.item(),
            batch_size
        )

        for name in ["cc", "sim", "kl", "mse"]:

            value = metrics[name].item()

            if not np.isfinite(value):

                raise RuntimeError(
                    f"Non-finite metric: {name}"
                )

            meters[name].update(
                value,
                batch_size
            )

        processed_batches += 1

        processed_images += batch_size

        if (
            batch_index % log_interval == 0
            or batch_index == 1
            or batch_index == total_batches
        ):

            progress.set_postfix({

                "loss": (
                    f"{meters['loss'].average:.4f}"
                ),

                "cc": (
                    f"{meters['cc'].average:.4f}"
                ),

                "sim": (
                    f"{meters['sim'].average:.4f}"
                )
            })

        if (
            max_batches is not None
            and processed_batches >= max_batches
        ):

            break

    progress.close()

    if device.type == "mps":

        torch.mps.synchronize()

    elif device.type == "cuda":

        torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - start_time

    results = {

        name: meter.average

        for name, meter in meters.items()
    }

    results["time"] = elapsed

    results["batches"] = processed_batches

    results["images"] = processed_images

    results["images_per_second"] = (
        processed_images / max(elapsed, 1e-8)
    )

    return results

# ==================================================
# MAIN TRAINING PIPELINE
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="Train spatial saliency model"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/spatial.yaml"
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run pilot training."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None
    )

    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=None
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None
    )

    args = parser.parse_args()

    config = load_config(
        ROOT / args.config
    )

    training_config = config["training"]

    seed = config["experiment"]["seed"]

    set_seed(seed)

    device = get_device(
        training_config["device"]
    )

    # ==============================================
    # EXPERIMENT MODE
    # ==============================================

    smoke_test = (
        args.max_train_batches is not None
        or args.max_val_batches is not None
    )

    if smoke_test:

        run_name = "smoke_test"

    elif args.pilot:

        run_name = "pilot"

    else:

        run_name = "full"

    epochs = (
        training_config["pilot_epochs"]
        if args.pilot
        else training_config["epochs"]
    )

    if args.epochs is not None:

        epochs = args.epochs

    if epochs < 1:

        raise ValueError(
            "Epochs must be positive."
        )

    for limit in [
        args.max_train_batches,
        args.max_val_batches
    ]:

        if limit is not None and limit < 1:

            raise ValueError(
                "Batch limits must be positive."
            )

    # ==============================================
    # OUTPUT DIRECTORIES
    # ==============================================

    checkpoint_dir = (
        ROOT
        / config["checkpoint"]["directory"]
        / run_name
    )

    logging_dir = (
        ROOT
        / config["logging"]["directory"]
        / run_name
    )

    if args.resume is None:

        if (
            (checkpoint_dir / "last.pth").exists()
            or (checkpoint_dir / "best.pth").exists()
            or (logging_dir / "training_history.csv").exists()
        ):

            raise FileExistsError(
                f"Existing experiment: {run_name}. "
                "Use --resume or move the old results."
            )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    logging_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # ==============================================
    # DATA LOADERS
    # ==============================================

    train_loader, val_loader = (
        create_salicon_dataloaders(

            batch_size=training_config["batch_size"],

            num_workers=training_config["num_workers"],

            seed=seed,

            metadata_path=(
                ROOT
                / config["dataset"]["metadata_path"]
            )
        )
    )

    train_generator = train_loader.generator

    # ==============================================
    # MODEL
    # ==============================================

    model = SpatialSaliencyModel(

        pretrained=(
            config["model"]["pretrained"]
            and args.resume is None
        )

    ).to(device)

    if config["model"]["freeze_encoder"]:

        model.freeze_encoder()

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    # ==============================================
    # LOSS FUNCTION
    # ==============================================

    criterion = SaliencyLoss(

        kl_weight=config["loss"]["kl_weight"],

        cc_weight=config["loss"]["cc_weight"],

        mse_weight=config["loss"]["mse_weight"]

    ).to(device)

    # ==============================================
    # OPTIMIZER AND SCHEDULER
    # ==============================================

    optimizer = build_optimizer(
        model,
        config
    )

    scheduler = build_scheduler(
        optimizer,
        config
    )

    early_stopping = EarlyStopping(

        patience=(
            config["early_stopping"]["patience"]
        ),

        min_delta=(
            config["early_stopping"]["min_delta"]
        ),

        enabled=(
            config["early_stopping"]["enabled"]
        )
    )

    # ==============================================
    # RESUME TRAINING
    # ==============================================

    start_epoch = 1

    best_val_loss = float("inf")

    history = []

    if args.resume is not None:

        checkpoint = load_checkpoint(

            path=ROOT / args.resume,

            model=model,

            optimizer=optimizer,

            scheduler=scheduler,

            early_stopping=early_stopping,

            train_generator=train_generator,

            restore_rng=True
        )

        start_epoch = checkpoint["epoch"] + 1

        best_val_loss = checkpoint["best_val_loss"]

        history = checkpoint["history"]

        print(
            "Resuming from epoch:",
            start_epoch
        )

    if start_epoch > epochs:

        raise ValueError(
            "Requested total epochs already completed."
        )

    # ==============================================
    # SAVE EXPERIMENT CONFIGURATION
    # ==============================================

    with open(
        logging_dir / "config.yaml",
        "w"
    ) as file:

        yaml.safe_dump(
            config,
            file,
            sort_keys=False
        )

    # ==============================================
    # TENSORBOARD
    # ==============================================

    writer = None

    if config["logging"]["tensorboard"]:

        writer = SummaryWriter(

            log_dir=str(
                logging_dir / "tensorboard"
            ),

            purge_step=(
                start_epoch
                if args.resume is not None
                else None
            )
        )

    # ==============================================
    # EXPERIMENT SUMMARY
    # ==============================================

    print("=" * 65)

    print("SPATIAL SALIENCY MODEL TRAINING")

    print("=" * 65)

    print("Experiment:", config["experiment"]["name"])

    print("Run mode:", run_name)

    print("Device:", device)

    print("Seed:", seed)

    print("Epochs:", epochs)

    print("Start epoch:", start_epoch)

    print("Batch size:", training_config["batch_size"])

    print("Training images:", len(train_loader.dataset))

    print("Validation images:", len(val_loader.dataset))

    print("Training batches:", len(train_loader))

    print("Validation batches:", len(val_loader))

    print("Total parameters:", total_parameters)

    print("Trainable parameters:", trainable_parameters)

    print("Learning rates:", get_learning_rates(optimizer))

    print("Train batch limit:", args.max_train_batches)

    print("Val batch limit:", args.max_val_batches)

    print("Checkpoint directory:", checkpoint_dir)

    print("Logging directory:", logging_dir)

    print("=" * 65)

    # ==============================================
    # TRAINING LOOP
    # ==============================================

    training_start = time.perf_counter()

    try:

        for epoch in range(
            start_epoch,
            epochs + 1
        ):

            epoch_start = time.perf_counter()

            print(
                f"\nEpoch {epoch}/{epochs}"
            )

            print("-" * 65)

            current_lrs = get_learning_rates(
                optimizer
            )

            # TRAIN

            train_results = train_one_epoch(

                model=model,

                dataloader=train_loader,

                criterion=criterion,

                optimizer=optimizer,

                device=device,

                epoch=epoch,

                gradient_clip=(
                    training_config["gradient_clip"]
                ),

                max_batches=args.max_train_batches,

                log_interval=(
                    config["logging"]["log_interval"]
                )
            )

            # VALIDATE

            val_results = validate_one_epoch(

                model=model,

                dataloader=val_loader,

                criterion=criterion,

                device=device,

                epoch=epoch,

                max_batches=args.max_val_batches,

                log_interval=(
                    config["logging"]["log_interval"]
                )
            )

            val_loss = val_results["loss"]

            if not math.isfinite(val_loss):

                raise RuntimeError(
                    "Non-finite validation loss."
                )

            # BEST CHECKPOINT SELECTION

            is_best = val_loss < best_val_loss

            if is_best:

                best_val_loss = val_loss

            # UPDATE SCHEDULER

            scheduler.step(val_loss)

            next_lrs = get_learning_rates(
                optimizer
            )

            # UPDATE EARLY STOPPING

            _, should_stop = early_stopping.step(
                val_loss
            )

            epoch_time = (
                time.perf_counter() - epoch_start
            )

            # ======================================
            # TRAINING HISTORY
            # ======================================

            record = {

                "epoch": epoch,

                "train_loss": train_results["loss"],

                "train_kl": train_results["kl"],

                "train_cc": train_results["cc"],

                "train_mse": train_results["mse"],

                "val_loss": val_results["loss"],

                "val_cc": val_results["cc"],

                "val_sim": val_results["sim"],

                "val_kl": val_results["kl"],

                "val_mse": val_results["mse"],

                "encoder_lr": current_lrs.get(
                    "encoder", 0.0
                ),

                "decoder_lr": current_lrs.get(
                    "decoder", 0.0
                ),

                "next_encoder_lr": next_lrs.get(
                    "encoder", 0.0
                ),

                "next_decoder_lr": next_lrs.get(
                    "decoder", 0.0
                ),

                "train_images": train_results["images"],

                "val_images": val_results["images"],

                "train_time": train_results["time"],

                "val_time": val_results["time"],

                "epoch_time": epoch_time,

                "train_images_per_second": (
                    train_results["images_per_second"]
                ),

                "val_images_per_second": (
                    val_results["images_per_second"]
                ),

                "best_val_loss": best_val_loss,

                "is_best": is_best,

                "early_stopping_counter": (
                    early_stopping.counter
                )
            }

            history.append(record)

            # SAVE CSV HISTORY

            pd.DataFrame(history).to_csv(

                logging_dir / "training_history.csv",

                index=False
            )

            # ======================================
            # TENSORBOARD LOGGING
            # ======================================

            if writer is not None:

                for name in [
                    "loss", "cc", "kl", "mse"
                ]:

                    writer.add_scalars(

                        f"Metrics/{name}",

                        {

                            "train": train_results[name],

                            "validation": val_results[name]
                        },

                        epoch
                    )

                writer.add_scalar(
                    "Validation/SIM",
                    val_results["sim"],
                    epoch
                )

                writer.add_scalar(
                    "LearningRate/Encoder",
                    current_lrs.get("encoder", 0.0),
                    epoch
                )

                writer.add_scalar(
                    "LearningRate/Decoder",
                    current_lrs.get("decoder", 0.0),
                    epoch
                )

                writer.add_scalar(
                    "Performance/EpochSeconds",
                    epoch_time,
                    epoch
                )

                writer.flush()

            # ======================================
            # SAVE CHECKPOINTS
            # ======================================

            checkpoint_arguments = {

                "model": model,

                "optimizer": optimizer,

                "scheduler": scheduler,

                "early_stopping": early_stopping,

                "epoch": epoch,

                "best_val_loss": best_val_loss,

                "history": history,

                "config": config,

                "train_generator": train_generator
            }

            if (
                is_best
                and config["checkpoint"]["save_best"]
            ):

                save_checkpoint(

                    path=checkpoint_dir / "best.pth",

                    **checkpoint_arguments
                )

                print("Best checkpoint saved.")

            if config["checkpoint"]["save_last"]:

                save_checkpoint(

                    path=checkpoint_dir / "last.pth",

                    **checkpoint_arguments
                )

            # ======================================
            # EPOCH SUMMARY
            # ======================================

            print("\nEPOCH SUMMARY")

            print("-" * 65)

            print(
                f"Train loss: {train_results['loss']:.6f}"
            )

            print(
                f"Val loss:   {val_results['loss']:.6f}"
            )

            print(
                f"Train CC:   {train_results['cc']:.6f}"
            )

            print(
                f"Val CC:     {val_results['cc']:.6f}"
            )

            print(
                f"Val SIM:    {val_results['sim']:.6f}"
            )

            print(
                f"Val KL:     {val_results['kl']:.6f}"
            )

            print(
                f"Val MSE:    {val_results['mse']:.6f}"
            )

            print(
                f"Best loss:  {best_val_loss:.6f}"
            )

            print(
                f"Epoch time: {epoch_time:.2f} seconds"
            )

            print(
                "Train throughput:",
                f"{train_results['images_per_second']:.2f}",
                "images/s"
            )

            print(
                "Validation throughput:",
                f"{val_results['images_per_second']:.2f}",
                "images/s"
            )

            print("Next learning rates:", next_lrs)

            print(
                "Early stopping counter:",
                early_stopping.counter
            )

            if device.type == "mps":

                memory = (
                    torch.mps.current_allocated_memory()
                    / 1024**2
                )

                print(
                    f"MPS allocated memory: {memory:.2f} MiB"
                )

            elif device.type == "cuda":

                memory = (
                    torch.cuda.memory_allocated(device)
                    / 1024**2
                )

                print(
                    f"CUDA allocated memory: {memory:.2f} MiB"
                )

            print("-" * 65)

            if should_stop:

                print(
                    "Early stopping triggered."
                )

                break

    except KeyboardInterrupt:

        print(
            "\nTraining interrupted by user."
        )

        print(
            "Resume from the last completed "
            "epoch checkpoint, if available."
        )

        return

    finally:

        if writer is not None:

            writer.close()

    # ==============================================
    # FINAL SUMMARY
    # ==============================================

    elapsed = (
        time.perf_counter() - training_start
    )

    print("\n" + "=" * 65)

    print("TRAINING COMPLETED")

    print("=" * 65)

    print("Run mode:", run_name)

    print("Completed epochs:", history[-1]["epoch"])

    print("Best validation loss:", best_val_loss)

    print(
        f"Session training time: {elapsed / 60:.2f} minutes"
    )

    print(
        "Best checkpoint:",
        checkpoint_dir / "best.pth"
    )

    print(
        "Last checkpoint:",
        checkpoint_dir / "last.pth"
    )

    print(
        "Training history:",
        logging_dir / "training_history.csv"
    )

    print("=" * 65)


if __name__ == "__main__":

    main()
