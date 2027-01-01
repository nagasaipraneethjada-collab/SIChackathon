"""Generate figures for the DHF1K extended evaluation."""

from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(
    description="Generate extended DHF1K evaluation figures."
)

parser.add_argument(
    "--published",
    action="store_true",
    help="Read tables from the published documentation package."
)

args = parser.parse_args()

LOCAL = (
    ROOT / "results/common_evaluation/extended_final_analysis"
)

PUBLISHED = (
    ROOT / "docs/common_evaluation/extended_results"
)

SOURCE = (
    PUBLISHED / "tables"
    if args.published
    else LOCAL
)

OUTPUT = (
    LOCAL / "reproduced_published_figures"
    if args.published
    else LOCAL / "figures"
)
OUTPUT.mkdir(parents=True, exist_ok=True)

primary = pd.read_csv(SOURCE / "primary_results.csv")
weighted = pd.read_csv(SOURCE / "video_weighted_results.csv")
videos = pd.read_csv(SOURCE / "per_video_results.csv")
counts = pd.read_csv(SOURCE / "video_improvement_counts.csv")

BASELINE = "#527DA5"
TEMPORAL = "#16836B"
NEGATIVE = "#C44E52"
REFERENCE = "#888888"

LABELS = {
    "cc": "CC",
    "sim": "SIM",
    "kl": "KL",
    "mse": "MSE",
    "nss": "NSS",
    "fixation_auc": "Fixation AUC",
    "sauc": "sAUC",
    "raw_mc_error": "Raw MC error",
    "normalized_mc_error": "Normalized MC error",
    "tcc": "TCC",
    "gt_tcc": "GT-TCC",
}

LOWER = {
    "kl", "mse",
    "raw_mc_error",
    "normalized_mc_error"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
})

SUBTITLE = (
    "DHF1K validation videos 601–650 | "
    "32,928 frames | Temporal V2 seed 0"
)

generated = []

def save(fig, name):
    for extension in ["png", "pdf"]:
        path = OUTPUT / f"{name}.{extension}"
        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.18
        )
        generated.append(path)
        print(f"Saved: {path.name}")

    plt.close(fig)

# -------------------------------------------------
# Figure 1: Individual metric comparison
# -------------------------------------------------

metrics = primary.metric.tolist()

fig, axes = plt.subplots(
    3, 4,
    figsize=(14, 10),
    layout="constrained"
)

for ax, metric in zip(axes.flat, metrics):

    row = primary.loc[
        primary.metric == metric
    ].iloc[0]

    values = [
        row.spatial_baseline,
        row.temporal_v2_seed0
    ]

    bars = ax.bar(
        [0, 1],
        values,
        color=[BASELINE, TEMPORAL],
        width=0.58
    )

    direction = (
        "Reference only"
        if metric == "gt_tcc"
        else "Lower is better"
        if metric in LOWER
        else "Higher is better"
    )

    ax.set_title(
        f"{LABELS[metric]}\n{direction}"
    )

    ax.set_xticks(
        [0, 1],
        ["Spatial", "Temporal V2"]
    )

    ax.set_ylim(0, max(values) * 1.22)

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=3,
        fontsize=9
    )

axes.flat[-1].axis("off")

fig.suptitle(
    "Extended saliency evaluation: model comparison\n"
    + SUBTITLE,
    fontsize=15,
    fontweight="bold"
)

save(fig, "01_extended_metric_comparison")

# -------------------------------------------------
# Figure 2: Relative improvement
# -------------------------------------------------

relative = primary.dropna(
    subset=["relative_improvement_pct"]
).copy()

labels = [
    LABELS[m] for m in relative.metric
]

values = relative.relative_improvement_pct.to_numpy()

fig, ax = plt.subplots(
    figsize=(10, 6),
    layout="constrained"
)

positions = np.arange(len(relative))

ax.barh(
    positions,
    values,
    color=[
        TEMPORAL if v >= 0 else NEGATIVE
        for v in values
    ],
    height=0.62
)

ax.set_yticks(positions, labels)
ax.invert_yaxis()
ax.axvline(0, color="#444444", linewidth=0.9)

for y, value in zip(positions, values):
    ax.text(
        value + (1 if value >= 0 else -1),
        y,
        f"{value:+.2f}%",
        va="center",
        ha="left" if value >= 0 else "right"
    )

ax.set_xlim(
    min(values.min() - 12, -15),
    values.max() + 15
)

ax.set_xlabel(
    "Relative improvement (%) — positive is better"
)

ax.set_title(
    "Relative performance improvement\n" + SUBTITLE,
    fontsize=13,
    fontweight="bold"
)

save(fig, "02_extended_relative_improvement")

# -------------------------------------------------
# Figure 3: Per-video improvement consistency
# -------------------------------------------------

fig, ax = plt.subplots(
    figsize=(10, 6.5),
    layout="constrained"
)

positions = np.arange(len(counts))

improved = counts.improved_videos.to_numpy()
degraded = counts.degraded_videos.to_numpy()
unchanged = counts.unchanged_videos.to_numpy()

ax.barh(
    positions,
    improved,
    color=TEMPORAL,
    label="Improved"
)

ax.barh(
    positions,
    degraded,
    left=improved,
    color=NEGATIVE,
    label="Degraded"
)

ax.barh(
    positions,
    unchanged,
    left=improved + degraded,
    color=REFERENCE,
    label="Unchanged"
)

for y, n in zip(positions, improved):
    ax.text(
        n / 2,
        y,
        f"{n}/50",
        ha="center",
        va="center",
        color="white",
        fontweight="bold"
    )

ax.set_yticks(
    positions,
    [LABELS[m] for m in counts.metric]
)

ax.invert_yaxis()
ax.set_xlim(0, 50)
ax.set_xlabel("Number of videos")

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.10),
    ncol=3,
    frameon=False
)

ax.set_title(
    "Per-video performance consistency\n" + SUBTITLE,
    fontsize=13,
    fontweight="bold"
)

save(fig, "03_extended_video_consistency")

# -------------------------------------------------
# Figure 4: Per-video performance distributions
# -------------------------------------------------

performance_metrics = [
    m for m in metrics if m != "gt_tcc"
]

fig, axes = plt.subplots(
    3, 4,
    figsize=(14, 10),
    layout="constrained"
)

for ax, metric in zip(axes.flat, performance_metrics):

    subset = videos[videos.metric == metric]

    values = [
        subset.spatial_baseline.to_numpy(),
        subset.temporal_v2_seed0.to_numpy()
    ]

    boxes = ax.boxplot(
        values,
        patch_artist=True,
        widths=0.52,
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "#333333",
            "markersize": 4
        },
        medianprops={
            "color": "#222222",
            "linewidth": 1.5
        },
        flierprops={
            "markersize": 3,
            "alpha": 0.5
        }
    )

    for box, color in zip(
        boxes["boxes"], [BASELINE, TEMPORAL]
    ):
        box.set_facecolor(color)
        box.set_alpha(0.65)

    ax.set_xticks(
        [1, 2],
        ["Spatial", "Temporal V2"]
    )

    arrow = "↓" if metric in LOWER else "↑"

    ax.set_title(
        f"{LABELS[metric]} {arrow}"
    )

for ax in list(axes.flat)[len(performance_metrics):]:
    ax.axis("off")

fig.suptitle(
    "Distribution of per-video mean performance\n"
    + SUBTITLE,
    fontsize=15,
    fontweight="bold"
)

save(fig, "04_extended_per_video_distributions")

# -------------------------------------------------
# Figure 5: Temporal correlation analysis
# -------------------------------------------------

tcc = primary.loc[
    primary.metric == "tcc"
].iloc[0]

gt = primary.loc[
    primary.metric == "gt_tcc"
].iloc[0]

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5.5),
    layout="constrained"
)

ax = axes[0]

bars = ax.bar(
    [0, 1, 2],
    [
        tcc.spatial_baseline,
        tcc.temporal_v2_seed0,
        gt.spatial_baseline
    ],
    color=[BASELINE, TEMPORAL, REFERENCE],
    width=0.6
)

ax.set_xticks(
    [0, 1, 2],
    ["Spatial", "Temporal V2", "GT-TCC"]
)

ax.set_ylim(0, 1.12)
ax.set_ylabel("Motion-compensated correlation")
ax.set_title("Transition-weighted correlation")

ax.bar_label(
    bars,
    fmt="%.6f",
    padding=4,
    fontsize=9
)

ax = axes[1]

subset = videos.loc[
    videos.metric == "tcc"
].sort_values("video_id")

ax.plot(
    subset.video_id,
    subset.spatial_baseline,
    color=BASELINE,
    linewidth=1.4,
    label="Spatial"
)

ax.plot(
    subset.video_id,
    subset.temporal_v2_seed0,
    color=TEMPORAL,
    linewidth=1.4,
    label="Temporal V2"
)

ax.set_xlabel("Video ID")
ax.set_ylabel("Per-video mean TCC")
ax.set_title("Temporal correlation across videos")
ax.legend(frameon=False)

fig.suptitle(
    "Motion-compensated temporal correlation\n"
    + SUBTITLE,
    fontsize=14,
    fontweight="bold"
)

fig.supxlabel(
    "GT-TCC is a contextual reference, not an upper bound.",
    fontsize=10
)

save(fig, "05_extended_temporal_correlation")

# -------------------------------------------------
# Final verification
# -------------------------------------------------

assert len(generated) == 10

for path in generated:
    assert path.is_file()
    assert path.stat().st_size > 0

print("\n===== FINAL RESULT =====")
print("Figures generated:", len(generated) // 2)
print("PNG files:", sum(p.suffix == ".png" for p in generated))
print("PDF files:", sum(p.suffix == ".pdf" for p in generated))
print("Output directory:", OUTPUT)
print("EXTENDED FIGURE GENERATION: PASS")
