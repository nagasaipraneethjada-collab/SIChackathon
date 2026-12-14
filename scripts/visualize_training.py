from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

HISTORY_PATH = (
    ROOT / "results/spatial_v1/full/training_history.csv"
)

BASELINE_PATH = (
    ROOT / "results/baselines/baseline_summary_full.csv"
)

OUTPUT_DIR = (
    ROOT / "results/spatial_v1/full/figures"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.figsize": (10, 6),
    "axes.spines.top": False,
    "axes.spines.right": False
})


def save_figure(fig, filename):
    path = OUTPUT_DIR / filename

    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")

    plt.close(fig)

    print(f"Saved: {filename}")


def add_epoch_markers(ax, best_epoch, last_epoch):
    ax.axvline(
        3,
        color="gray",
        linestyle=":",
        label="Pilot completed"
    )

    ax.axvline(
        best_epoch,
        color="green",
        linestyle="--",
        label=f"Best checkpoint (Epoch {best_epoch})"
    )

    ax.axvline(
        last_epoch,
        color="red",
        linestyle=":",
        label=f"Early stopping (Epoch {last_epoch})"
    )


def format_axis(ax, title, ylabel, epochs):
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_xticks(epochs)
    ax.grid(alpha=0.25)
    ax.legend()


def main():

    history = pd.read_csv(HISTORY_PATH)
    baselines = pd.read_csv(BASELINE_PATH)

    epochs = history["epoch"]

    best = history.loc[
        history["val_loss"].idxmin()
    ]

    best_epoch = int(best["epoch"])
    last_epoch = int(epochs.iloc[-1])

    print("=" * 65)
    print("SPATIAL MODEL TRAINING VISUALIZATION")
    print("=" * 65)

    print("Completed epochs:", last_epoch)
    print("Best epoch:", best_epoch)

    # -------------------------------------------------
    # 1. Training and validation loss
    # -------------------------------------------------

    fig, ax = plt.subplots()

    ax.plot(
        epochs, history["train_loss"],
        marker="o", label="Training loss"
    )

    ax.plot(
        epochs, history["val_loss"],
        marker="s", label="Validation loss"
    )

    add_epoch_markers(ax, best_epoch, last_epoch)

    format_axis(
        ax, "Training and Validation Loss",
        "Composite loss", epochs
    )

    save_figure(fig, "01_training_validation_loss.png")

    # -------------------------------------------------
    # 2. Training and validation CC
    # -------------------------------------------------

    fig, ax = plt.subplots()

    ax.plot(
        epochs, history["train_cc"],
        marker="o", label="Training CC"
    )

    ax.plot(
        epochs, history["val_cc"],
        marker="s", label="Validation CC"
    )

    add_epoch_markers(ax, best_epoch, last_epoch)

    format_axis(
        ax, "Training and Validation CC",
        "Correlation coefficient", epochs
    )

    save_figure(fig, "02_training_validation_cc.png")

    # -------------------------------------------------
    # 3, 4, 5. Individual validation metrics
    # -------------------------------------------------

    metric_settings = [
        (
            "val_sim",
            "Validation Similarity Score",
            "SIM",
            "03_validation_sim.png"
        ),
        (
            "val_kl",
            "Validation KL Divergence",
            "KL divergence",
            "04_validation_kl.png"
        ),
        (
            "val_mse",
            "Validation Mean Squared Error",
            "MSE",
            "05_validation_mse.png"
        )
    ]

    for column, title, ylabel, filename in metric_settings:

        fig, ax = plt.subplots()

        ax.plot(
            epochs,
            history[column],
            marker="o",
            label=ylabel
        )

        add_epoch_markers(ax, best_epoch, last_epoch)

        format_axis(ax, title, ylabel, epochs)

        save_figure(fig, filename)

    # -------------------------------------------------
    # 6. Learning rate schedule
    # -------------------------------------------------

    fig, ax = plt.subplots()

    ax.step(
        epochs, history["encoder_lr"],
        where="post", label="Encoder LR"
    )

    ax.step(
        epochs, history["decoder_lr"],
        where="post", label="Decoder LR"
    )

    ax.set_yscale("log")

    add_epoch_markers(ax, best_epoch, last_epoch)

    format_axis(
        ax, "Learning Rate Schedule",
        "Learning rate (log scale)", epochs
    )

    save_figure(fig, "06_learning_rate_schedule.png")

    # -------------------------------------------------
    # 7. Generalization gap
    # -------------------------------------------------

    gap = history["val_loss"] - history["train_loss"]

    fig, ax = plt.subplots()

    ax.plot(
        epochs, gap,
        marker="o", label="Validation - training loss"
    )

    ax.axhline(0, color="black", linestyle="--")

    add_epoch_markers(ax, best_epoch, last_epoch)

    format_axis(
        ax, "Training and Validation Loss Gap",
        "Loss difference", epochs
    )

    save_figure(fig, "07_generalization_gap.png")

    # -------------------------------------------------
    # 8. Training duration
    # -------------------------------------------------

    fig, ax = plt.subplots()

    epoch_minutes = history["epoch_time"] / 60

    ax.bar(
        epochs, epoch_minutes,
        label="Epoch duration"
    )

    ax.axhline(
        epoch_minutes.mean(),
        color="red",
        linestyle="--",
        label="Mean duration"
    )

    format_axis(
        ax, "Training and Validation Time per Epoch",
        "Duration (minutes)", epochs
    )

    save_figure(fig, "08_epoch_duration.png")

    # -------------------------------------------------
    # 9. Baseline comparison
    # -------------------------------------------------

    model_names = [
        "Uniform",
        "Centre bias",
        "Untrained",
        "Trained"
    ]

    baseline_names = [
        "uniform",
        "centre_bias",
        "untrained_model"
    ]

    metrics = ["cc", "sim", "kl", "mse"]

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 9)
    )

    for ax, metric in zip(axes.flat, metrics):

        values = []

        for baseline_name in baseline_names:

            row = baselines.loc[
                baselines["baseline"] == baseline_name
            ]

            values.append(
                float(row[metric].iloc[0])
            )

        values.append(float(best[f"val_{metric}"]))

        bars = ax.bar(
            model_names,
            values,
            color=[
                "#9CA3AF",
                "#60A5FA",
                "#F59E0B",
                "#16A34A"
            ]
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=3,
            fontsize=9
        )

        direction = "Higher" if metric in [
            "cc", "sim"
        ] else "Lower"

        ax.set_title(
            f"{metric.upper()} ({direction} is better)"
        )

        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.2)
        ax.margins(y=0.18)

    fig.suptitle(
        "Spatial Saliency Model vs Baselines",
        fontsize=16
    )

    save_figure(fig, "09_baseline_comparison.png")

    print("\n" + "=" * 65)
    print("ALL TRAINING GRAPHS GENERATED")
    print("=" * 65)

    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()