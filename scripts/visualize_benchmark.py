from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_DIR = (
    ROOT / "results/spatial_v1/full/benchmark"
)

OUTPUT_DIR = BENCHMARK_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results = pd.read_csv(
    BENCHMARK_DIR / "inference_benchmark.csv"
)

size = pd.read_csv(
    BENCHMARK_DIR / "model_size.csv"
).iloc[0]

model_results = results.loc[
    results["benchmark"] == "model_only"
]

pipeline_results = results.loc[
    results["benchmark"] == "preprocessing_inclusive"
]

plt.style.use("seaborn-v0_8-whitegrid")

CPU_COLOR = "#64748b"
MPS_COLOR = "#2563eb"
GREEN = "#16a34a"


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", filename)


# -------------------------------------------------
# 1. Model parameter distribution
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 6))

ax.pie(
    [
        size["encoder_parameters"],
        size["decoder_parameters"]
    ],
    labels=["Encoder", "Decoder"],
    autopct="%1.2f%%",
    colors=[MPS_COLOR, "#f59e0b"],
    startangle=90,
    wedgeprops={"width": 0.45}
)

ax.set_title("Spatial Model Parameter Distribution")

save_figure(
    fig,
    "01_parameter_distribution.png"
)


# -------------------------------------------------
# 2. Model size comparison
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

labels = [
    "Inference weights",
    "Training checkpoint",
    "Project size limit"
]

values = [
    size["weights_size_mb"],
    size["checkpoint_size_mib"] * 1024**2 / 1e6,
    16
]

bars = ax.bar(
    labels,
    values,
    color=[GREEN, CPU_COLOR, "#f59e0b"]
)

ax.bar_label(bars, fmt="%.2f MB", padding=4)

ax.set_ylabel("Size (MB)")
ax.set_title("Spatial Model Size Comparison")
ax.set_ylim(0, 19)

save_figure(
    fig,
    "02_model_size_comparison.png"
)


# -------------------------------------------------
# 3. CPU vs MPS latency
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

x = np.arange(3)
width = 0.35

for device, offset, color in [
    ("cpu", -width / 2, CPU_COLOR),
    ("mps", width / 2, MPS_COLOR)
]:

    subset = model_results.loc[
        model_results["device"] == device
    ].sort_values("batch_size")

    bars = ax.bar(
        x + offset,
        subset["mean_latency_ms"],
        width,
        label=device.upper(),
        color=color
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

ax.set_xticks(x, ["Batch 1", "Batch 4", "Batch 8"])
ax.set_ylabel("Mean batch latency (ms)")
ax.set_title("CPU vs MPS Inference Latency")
ax.legend()
ax.set_ylim(0, 120)

save_figure(
    fig,
    "03_inference_latency.png"
)


# -------------------------------------------------
# 4. Inference throughput
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

for device, offset, color in [
    ("cpu", -width / 2, CPU_COLOR),
    ("mps", width / 2, MPS_COLOR)
]:

    subset = model_results.loc[
        model_results["device"] == device
    ].sort_values("batch_size")

    bars = ax.bar(
        x + offset,
        subset["throughput_images_per_sec"],
        width,
        label=device.upper(),
        color=color
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

ax.set_xticks(x, ["Batch 1", "Batch 4", "Batch 8"])
ax.set_ylabel("Images per second")
ax.set_title("CPU vs MPS Inference Throughput")
ax.legend()
ax.set_ylim(0, 700)

save_figure(
    fig,
    "04_inference_throughput.png"
)


# -------------------------------------------------
# 5. Single-frame latency comparison
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

labels = [
    "CPU model",
    "CPU pipeline",
    "MPS model",
    "MPS pipeline"
]

values = []

for device in ["cpu", "mps"]:

    model_row = model_results.loc[
        (model_results["device"] == device)
        & (model_results["batch_size"] == 1)
    ].iloc[0]

    pipeline_row = pipeline_results.loc[
        pipeline_results["device"] == device
    ].iloc[0]

    values.extend([
        model_row["mean_latency_ms"],
        pipeline_row["mean_latency_ms"]
    ])

bars = ax.bar(
    labels,
    values,
    color=[
        CPU_COLOR,
        CPU_COLOR,
        MPS_COLOR,
        MPS_COLOR
    ]
)

ax.bar_label(bars, fmt="%.2f ms", padding=3)

ax.axhline(
    40,
    color="red",
    linestyle="--",
    label="40 ms target"
)

ax.set_ylabel("Mean latency (ms)")
ax.set_title("Single-Frame Processing Latency")
ax.set_ylim(0, 55)
ax.legend()

save_figure(
    fig,
    "05_single_frame_latency.png"
)


# -------------------------------------------------
# 6. Latency consistency
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 5))

single_frame = results.loc[
    results["batch_size"] == 1
]

labels = [
    f"{row.device.upper()}\n"
    f"{'Model' if row.benchmark == 'model_only' else 'Pipeline'}"
    for row in single_frame.itertuples()
]

x = np.arange(len(labels))
width = 0.25

for column, offset, label, color in [
    ("mean_latency_ms", -width, "Mean", "#2563eb"),
    ("median_latency_ms", 0, "Median", "#16a34a"),
    ("p95_latency_ms", width, "P95", "#f59e0b")
]:

    bars = ax.bar(
        x + offset,
        single_frame[column],
        width,
        label=label,
        color=color
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=2,
        fontsize=8
    )

ax.set_xticks(x, labels)
ax.set_ylabel("Latency (ms)")
ax.set_title("Single-Frame Latency Consistency")
ax.set_ylim(0, 60)
ax.legend()

save_figure(
    fig,
    "06_latency_consistency.png"
)

print("\n" + "=" * 65)
print("ALL BENCHMARK GRAPHS GENERATED")
print("=" * 65)

print("Output directory:", OUTPUT_DIR)