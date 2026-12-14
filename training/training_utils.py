
import math
import random

from pathlib import Path

import numpy as np
import torch


# ==================================================
# OPTIMIZER
# ==================================================

def build_optimizer(model, config):

    training_config = config["training"]

    if training_config["optimizer"].lower() != "adamw":

        raise ValueError(
            "Only AdamW is currently supported."
        )

    encoder_parameters = [
        p for p in model.encoder.parameters()
        if p.requires_grad
    ]

    decoder_parameters = [
        p for p in model.decoder.parameters()
        if p.requires_grad
    ]

    parameter_groups = []

    if encoder_parameters:

        parameter_groups.append({

            "params": encoder_parameters,

            "lr": training_config["encoder_lr"],

            "name": "encoder"
        })

    if decoder_parameters:

        parameter_groups.append({

            "params": decoder_parameters,

            "lr": training_config["decoder_lr"],

            "name": "decoder"
        })

    if not parameter_groups:

        raise ValueError(
            "No trainable parameters found."
        )

    optimizer = torch.optim.AdamW(

        parameter_groups,

        weight_decay=(
            training_config["weight_decay"]
        )
    )

    return optimizer


# ==================================================
# LEARNING RATE SCHEDULER
# ==================================================

def build_scheduler(optimizer, config):

    scheduler_config = config["scheduler"]

    if scheduler_config["name"] != "reduce_on_plateau":

        raise ValueError(
            "Unsupported scheduler."
        )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(

            optimizer,

            mode=scheduler_config["mode"],

            factor=scheduler_config["factor"],

            patience=scheduler_config["patience"],

            threshold=(
                config["early_stopping"]["min_delta"]
            ),

            threshold_mode="abs",

            min_lr=scheduler_config["min_lr"]
        )
    )

    return scheduler


# ==================================================
# LEARNING RATE MONITORING
# ==================================================

def get_learning_rates(optimizer):

    return {

        group.get("name", f"group_{index}"):

        float(group["lr"])

        for index, group
        in enumerate(optimizer.param_groups)
    }


# ==================================================
# EARLY STOPPING
# ==================================================

class EarlyStopping:

    def __init__(
        self,
        patience=5,
        min_delta=0.0001,
        enabled=True
    ):

        if patience < 1:

            raise ValueError(
                "Patience must be positive."
            )

        self.patience = patience

        self.min_delta = min_delta

        self.enabled = enabled

        self.best_loss = float("inf")

        self.counter = 0

        self.should_stop = False

    def step(self, validation_loss):

        validation_loss = float(validation_loss)

        if not math.isfinite(validation_loss):

            raise ValueError(
                "Validation loss must be finite."
            )

        improved = (

            validation_loss

            < self.best_loss - self.min_delta
        )

        if improved:

            self.best_loss = validation_loss

            self.counter = 0

        else:

            self.counter += 1

        self.should_stop = (

            self.enabled

            and self.counter >= self.patience
        )

        return improved, self.should_stop

    def state_dict(self):

        return {

            "patience": self.patience,

            "min_delta": self.min_delta,

            "enabled": self.enabled,

            "best_loss": self.best_loss,

            "counter": self.counter,

            "should_stop": self.should_stop
        }

    def load_state_dict(self, state):

        self.patience = state["patience"]

        self.min_delta = state["min_delta"]

        self.enabled = state["enabled"]

        self.best_loss = state["best_loss"]

        self.counter = state["counter"]

        self.should_stop = state["should_stop"]


# ==================================================
# RANDOM NUMBER GENERATOR STATES
# ==================================================

def capture_rng_state():

    state = {

        "python": random.getstate(),

        "numpy": np.random.get_state(),

        "torch": torch.get_rng_state()
    }

    if torch.cuda.is_available():

        state["cuda"] = (
            torch.cuda.get_rng_state_all()
        )

    if torch.backends.mps.is_available():

        state["mps"] = (
            torch.mps.get_rng_state()
        )

    return state


# ==================================================
# CHECKPOINT SAVING
# ==================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    early_stopping,
    epoch,
    best_val_loss,
    history,
    config,
    train_generator=None
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": (
            optimizer.state_dict()
        ),

        "scheduler_state_dict": (
            scheduler.state_dict()
        ),

        "early_stopping_state_dict": (
            early_stopping.state_dict()
        ),

        "best_val_loss": float(best_val_loss),

        "history": history,

        "config": config,

        "rng_state": capture_rng_state()
    }

    if train_generator is not None:

        checkpoint["train_generator_state"] = (
            train_generator.get_state()
        )

    # Save to a temporary file first.
    # This protects an existing checkpoint
    # if saving is interrupted.

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(
        checkpoint,
        temporary_path
    )

    temporary_path.replace(path)

    return path


# ==================================================
# CHECKPOINT LOADING
# ==================================================

def load_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    early_stopping=None,
    train_generator=None,
    restore_rng=False
):

    path = Path(path)

    if not path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    # Only load checkpoints created by us
    # or obtained from trusted sources.

    checkpoint = torch.load(

        path,

        map_location="cpu",

        weights_only=False
    )

    model.load_state_dict(

        checkpoint["model_state_dict"],

        strict=True
    )

    if optimizer is not None:

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    if scheduler is not None:

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

    if early_stopping is not None:

        early_stopping.load_state_dict(
            checkpoint["early_stopping_state_dict"]
        )

    if (
        train_generator is not None
        and "train_generator_state" in checkpoint
    ):

        train_generator.set_state(
            checkpoint["train_generator_state"]
        )

    if restore_rng:

        state = checkpoint["rng_state"]

        random.setstate(state["python"])

        np.random.set_state(state["numpy"])

        torch.set_rng_state(state["torch"])

        if (
            "cuda" in state
            and torch.cuda.is_available()
        ):

            torch.cuda.set_rng_state_all(
                state["cuda"]
            )

        if (
            "mps" in state
            and torch.backends.mps.is_available()
        ):

            torch.mps.set_rng_state(
                state["mps"]
            )

    return checkpoint
