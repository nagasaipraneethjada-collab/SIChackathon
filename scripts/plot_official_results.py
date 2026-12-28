"""Generate publication figures from audited DHF1K results."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT = (
    PROJECT_ROOT
    / "results/common_evaluation/final_analysis"
)

PUBLISHED_INPUT = (
    PROJECT_ROOT
    / "docs/common_evaluation/final_results/tables"
)

PUBLISHED_OUTPUT = (
    PROJECT_ROOT
    / "results/common_evaluation/reproduced_figures"
)

ROOT = DEFAULT_INPUT
OUTPUT = ROOT / "figures"

METRICS = [
    "cc",
    "sim",
    "kl",
    "mse",
    "raw_mc_error",
    "normalized_mc_error",
]

LABELS = {
    "cc": "CC",
    "sim": "SIM",
    "kl": "KL",
    "mse": "MSE",
    "raw_mc_error": "Raw MC error",
    "normalized_mc_error": "Normalized MC error",
}

DIRECTIONS = {
    "cc": 1,
    "sim": 1,
    "kl": -1,
    "mse": -1,
    "raw_mc_error": -1,
    "normalized_mc_error": -1,
}

COLORS = {
    "Spatial": "#64748b",
    "V1": "#d97706",
    "V2": "#0d9488",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.20,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

GENERATED = []


def load_table(filename, expected_rows):
    path = ROOT / filename

    assert path.is_file(), f"Missing: {path}"

    table = pd.read_csv(path)

    assert len(table) == expected_rows, filename

    return table


def save(fig, name):
    for extension in ("png", "pdf"):
        path = OUTPUT / f"{name}.{extension}"

        fig.savefig(
            path,
            bbox_inches="tight",
            facecolor="white",
            dpi=300,
        )

        assert path.is_file()
        assert path.stat().st_size > 1000

        GENERATED.append(path)

    plt.close(fig)

    print(f"PASS: {name} (PNG + PDF)")


def metric_row(table, metric):
    rows = table.loc[table["metric"] == metric]

    assert len(rows) == 1, metric

    return rows.iloc[0]


def metric_title(metric):
    arrow = "↑" if DIRECTIONS[metric] == 1 else "↓"

    return f"{LABELS[metric]} {arrow}"


def figure_01(primary):
    fig, axes = plt.subplots(
        2, 3, figsize=(13, 7),
        constrained_layout=True,
    )

    for ax, metric in zip(axes.flat, METRICS):
        row = metric_row(primary, metric)

        values = [
            row["spatial_mean"],
            row["v1_mean"],
            row["v2_mean"],
        ]

        errors = [
            0,
            row["v1_seed_std"],
            row["v2_seed_std"],
        ]

        bars = ax.bar(
            ["Spatial", "V1", "V2"],
            values,
            yerr=errors,
            capsize=4,
            color=list(COLORS.values()),
            width=0.65,
        )

        ax.set_title(metric_title(metric))
        ax.set_ylim(
            0,
            max(np.array(values) + errors) * 1.25,
        )

        ax.bar_label(
            bars,
            labels=[f"{v:.4f}" for v in values],
            padding=5,
            fontsize=9,
        )

    fig.suptitle(
        "Continuous DHF1K validation: model comparison",
        fontsize=15,
        fontweight="bold",
    )

    fig.supxlabel(
        "100 videos | Temporal models: mean ± sample SD "
        "over 3 seeds | Spatial: fixed baseline",
        fontsize=9,
    )

    save(fig, "01_model_metric_comparison")


def figure_02(primary):
    table = primary.set_index("metric").loc[METRICS]

    y = np.arange(len(METRICS))

    fig, ax = plt.subplots(
        figsize=(11, 6),
        constrained_layout=True,
    )

    for version, offset, column in [
        ("V1", -0.18, "v1_vs_spatial_pct"),
        ("V2", 0.18, "v2_vs_spatial_pct"),
    ]:
        values = table[column].to_numpy()

        bars = ax.barh(
            y + offset,
            values,
            height=0.32,
            color=COLORS[version],
            label=version,
        )

        ax.bar_label(
            bars,
            labels=[f"{v:+.1f}%" for v in values],
            padding=4,
            fontsize=9,
        )

    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_yticks(y, [LABELS[m] for m in METRICS])
    ax.invert_yaxis()
    ax.set_xlim(-25, 100)
    ax.set_xlabel("Relative improvement over spatial baseline (%)")
    ax.set_title(
        "Temporal stability and saliency accuracy trade-offs",
        fontweight="bold",
    )
    ax.legend(loc="lower right")

    fig.supxlabel(
        "Positive values indicate better performance.",
        fontsize=9,
    )

    save(fig, "02_relative_improvement")


def figure_03(seeds, primary):
    data = seeds.loc[
        seeds["aggregation"] != "video_weighted"
    ]

    fig, axes = plt.subplots(
        2, 3, figsize=(13, 7),
        constrained_layout=True,
    )

    markers = ["o", "s", "^"]

    for ax, metric in zip(axes.flat, METRICS):
        row = metric_row(primary, metric)

        ax.axhline(
            row["spatial_mean"],
            color=COLORS["Spatial"],
            linestyle="--",
            label="Spatial baseline",
        )

        for position, version in enumerate(["V1", "V2"]):
            group = data.loc[
                (data["metric"] == metric)
                & (data["version"] == version)
            ].sort_values("seed")

            assert len(group) == 3

            values = group["temporal_mean"].to_numpy()

            ax.errorbar(
                position,
                values.mean(),
                yerr=values.std(ddof=1),
                fmt="D",
                color=COLORS[version],
                capsize=5,
                markersize=5,
                zorder=3,
            )

            for seed, value in enumerate(values):
                ax.scatter(
                    position + (seed - 1) * 0.10,
                    value,
                    marker=markers[seed],
                    color=COLORS[version],
                    edgecolor="white",
                    s=55,
                    zorder=4,
                )

        ax.set_xticks([0, 1], ["V1", "V2"])
        ax.set_xlim(-0.45, 1.45)
        ax.set_title(metric_title(metric))

    fig.suptitle(
        "Reproducibility across three training seeds",
        fontsize=15,
        fontweight="bold",
    )

    fig.supxlabel(
        "Circle / square / triangle: seeds 0 / 1 / 2 | "
        "Diamond: mean ± sample SD | "
        "Dashed line: spatial baseline",
        fontsize=9,
    )

    save(fig, "03_seed_variability")


def figure_04(videos):
    # Average across seeds within each video.
    # Each box therefore contains 100 video observations,
    # rather than treating 300 video-seed pairs as independent.

    data = videos.groupby(
        ["version", "video_id", "metric"],
        as_index=False,
    )["absolute_improvement"].mean()

    fig, axes = plt.subplots(
        2, 3, figsize=(13, 7),
        constrained_layout=True,
    )

    for ax, metric in zip(axes.flat, METRICS):
        groups = []

        for version in ("V1", "V2"):
            values = data.loc[
                (data["version"] == version)
                & (data["metric"] == metric),
                "absolute_improvement",
            ].to_numpy()

            assert len(values) == 100

            groups.append(values)

        bp = ax.boxplot(
            groups,
            positions=[1, 2],
            patch_artist=True,
            widths=0.55,
            medianprops={"color": "black"},
            flierprops={
                "markersize": 3,
                "alpha": 0.45,
            },
        )

        for patch, version in zip(
            bp["boxes"], ("V1", "V2")
        ):
            patch.set_facecolor(COLORS[version])
            patch.set_alpha(0.70)

        ax.axhline(
            0, color="black",
            linestyle="--", linewidth=0.8,
        )

        ax.set_xticks([1, 2], ["V1", "V2"])
        ax.set_title(LABELS[metric])
        ax.set_ylabel("Absolute improvement")

    fig.suptitle(
        "Distribution of per-video improvement",
        fontsize=15,
        fontweight="bold",
    )

    fig.supxlabel(
        "100 videos per box; each video averaged over "
        "3 seeds. Positive values indicate improvement.",
        fontsize=9,
    )

    save(fig, "04_per_video_distribution")


def figure_05(consistency):
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5.5),
        sharey=True,
        constrained_layout=True,
    )

    shades = [
        "#d1d5db",
        "#a7c9c4",
        "#5ca89e",
        "#0d9488",
    ]

    y = np.arange(len(METRICS))

    for ax, version in zip(axes, ("V1", "V2")):
        data = consistency.loc[
            consistency["version"] == version
        ].set_index("metric").loc[METRICS]

        left = np.zeros(len(METRICS))

        for count, color in enumerate(shades):
            values = data[
                f"improved_in_{count}_seeds"
            ].to_numpy()

            ax.barh(
                y,
                values,
                left=left,
                color=color,
                label=f"{count}/3 seeds",
                height=0.62,
            )

            for i, value in enumerate(values):
                if value >= 8:
                    ax.text(
                        left[i] + value / 2,
                        i,
                        str(int(value)),
                        ha="center",
                        va="center",
                        fontsize=9,
                        color=(
                            "white" if count == 3
                            else "black"
                        ),
                    )

            left += values

        assert np.all(left == 100)

        ax.set_xlim(0, 100)
        ax.set_xlabel("Number of videos")
        ax.set_title(version, fontweight="bold")
        ax.set_yticks(y, [LABELS[m] for m in METRICS])

    axes[0].invert_yaxis()

    handles, labels = axes[1].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=4,
    )

    fig.suptitle(
        "Consistency of improvement across training seeds",
        fontsize=15,
        fontweight="bold",
    )

    save(fig, "05_cross_seed_video_consistency")


def figure_06(seeds, primary):
    data = seeds.loc[
        seeds["aggregation"] != "video_weighted"
    ]

    paired = data.pivot(
        index=["version", "seed"],
        columns="metric",
        values="temporal_mean",
    ).reset_index()

    fig, ax = plt.subplots(
        figsize=(9, 6),
        constrained_layout=True,
    )

    x = metric_row(
        primary, "normalized_mc_error"
    )["spatial_mean"]

    y = metric_row(primary, "cc")["spatial_mean"]

    ax.scatter(
        x, y,
        color=COLORS["Spatial"],
        marker="X",
        s=150,
        label="Spatial baseline",
        zorder=5,
    )

    markers = ["o", "s", "^"]

    for version in ("V1", "V2"):
        group = paired.loc[
            paired["version"] == version
        ].sort_values("seed")

        for row in group.itertuples(index=False):
            ax.scatter(
                row.normalized_mc_error,
                row.cc,
                marker=markers[int(row.seed)],
                color=COLORS[version],
                s=80,
                label=(
                    version if row.seed == 0 else None
                ),
            )

        ax.scatter(
            group["normalized_mc_error"].mean(),
            group["cc"].mean(),
            marker="D",
            facecolors="none",
            edgecolors=COLORS[version],
            linewidths=1.8,
            s=180,
        )

    ax.axhline(
        y,
        color=COLORS["Spatial"],
        linestyle="--",
        alpha=0.5,
    )

    ax.set_xlabel("Normalized motion-compensated error (lower is better)")
    ax.set_ylabel("Correlation coefficient (higher is better)")
    ax.set_title(
        "Accuracy versus temporal stability",
        fontweight="bold",
    )

    ax.set_xlim(0.025, 0.13)
    ax.set_ylim(0.34, 0.43)

    ax.text(
        0.03, 0.425,
        "Preferred direction: upper left",
        fontsize=9,
    )

    ax.legend(loc="lower right")

    fig.supxlabel(
        "Individual seeds shown separately; "
        "outlined diamonds indicate three-seed means.",
        fontsize=9,
    )

    save(fig, "06_accuracy_temporal_tradeoff")


def figure_07(primary, secondary):
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 6),
        sharey=True,
        constrained_layout=True,
    )

    y = np.arange(len(METRICS))

    for ax, version in zip(axes, ("V1", "V2")):
        column = f"{version.lower()}_vs_spatial_pct"

        p = primary.set_index("metric").loc[
            METRICS, column
        ].to_numpy()

        s = secondary.set_index("metric").loc[
            METRICS, column
        ].to_numpy()

        ax.barh(
            y - 0.17,
            p,
            height=0.30,
            color=COLORS[version],
            label="Observation-weighted",
        )

        ax.barh(
            y + 0.17,
            s,
            height=0.30,
            color=COLORS[version],
            alpha=0.40,
            hatch="//",
            label="Video-weighted",
        )

        ax.axvline(
            0, color="black", linewidth=0.8
        )

        ax.set_xlim(-20, 95)
        ax.set_xlabel("Relative improvement (%)")
        ax.set_title(version, fontweight="bold")
        ax.set_yticks(y, [LABELS[m] for m in METRICS])
    axes[0].invert_yaxis()

    from matplotlib.patches import Patch

    handles = [
        Patch(
            facecolor="#64748b",
            label="Observation-weighted",
        ),
        Patch(
            facecolor="#d1d5db",
            edgecolor="#64748b",
            hatch="//",
            label="Video-weighted",
        ),
    ]

    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=2,
        fontsize=9,
    )

    fig.suptitle(
        "Sensitivity to evaluation aggregation",
        fontsize=15,
        fontweight="bold",
    )

    save(fig, "07_aggregation_comparison")


def main():
    print("===== LOADING VERIFIED ANALYSIS TABLES =====")

    seeds = load_table("seed_results.csv", 72)
    primary = load_table("primary_comparison.csv", 6)
    secondary = load_table(
        "video_weighted_comparison.csv", 6
    )
    videos = load_table("per_video_results.csv", 3600)
    consistency = load_table(
        "video_seed_consistency.csv", 12
    )

    for table in [
        seeds, primary, secondary, videos, consistency
    ]:
        numeric = table.select_dtypes(include="number")

        assert np.isfinite(
            numeric.to_numpy()
        ).all(), "Nonfinite analysis values"

        assert set(table["metric"]) == set(METRICS)

    assert set(seeds["seed"]) == {0, 1, 2}

    assert set(videos["video_id"]) == set(
        range(601, 701)
    )

    print("PASS: Analysis table validation")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("\n===== GENERATING FIGURES =====")

    figure_01(primary)
    figure_02(primary)
    figure_03(seeds, primary)
    figure_04(videos)
    figure_05(consistency)
    figure_06(seeds, primary)
    figure_07(primary, secondary)

    assert len(GENERATED) == 14

    print("\n===== OUTPUT VERIFICATION =====")

    for path in GENERATED:
        if path.suffix == ".png":
            image = plt.imread(path)

            height, width = image.shape[:2]

            assert width >= 1000
            assert height >= 1000

            print(
                f"PASS: {path.name}: "
                f"{width} x {height} pixels"
            )

        else:
            with path.open("rb") as handle:
                assert handle.read(5) == b"%PDF-"

            print(
                f"PASS: {path.name}: "
                f"{path.stat().st_size:,} bytes"
            )

    assert not plt.get_fignums()

    print("\n===== FINAL RESULT =====")
    print("Research figures: 7")
    print("High-resolution PNG files: 7")
    print("Vector PDF files: 7")
    print("Total generated files: 14")
    print(f"Output directory: {OUTPUT}")
    print("PUBLICATION FIGURE GENERATION: PASS")


def configure_paths(argv=None):
    global ROOT, OUTPUT

    parser = argparse.ArgumentParser(
        description=(
            "Generate publication figures from audited "
            "DHF1K analysis tables."
        )
    )

    inputs = parser.add_mutually_exclusive_group()

    inputs.add_argument(
        "--published",
        action="store_true",
        help="Use the published analysis tables.",
    )

    inputs.add_argument(
        "--input-dir",
        type=Path,
        help="Directory containing analysis CSV files.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Destination directory for generated figures.",
    )

    args = parser.parse_args(argv)

    if args.published:
        ROOT = PUBLISHED_INPUT
        default_output = PUBLISHED_OUTPUT
    elif args.input_dir is not None:
        ROOT = args.input_dir.expanduser().resolve()
        default_output = ROOT / "figures"
    else:
        ROOT = DEFAULT_INPUT
        default_output = ROOT / "figures"

    OUTPUT = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else default_output
    )

    protected = (
        PROJECT_ROOT
        / "docs/common_evaluation/final_results"
    ).resolve()

    resolved_output = OUTPUT.resolve()

    if (
        resolved_output == protected
        or protected in resolved_output.parents
    ):
        parser.error(
            "Output must not overwrite verified "
            "publication artifacts."
        )

    if not ROOT.is_dir():
        parser.error(f"Input directory does not exist: {ROOT}")

    GENERATED.clear()

    print(f"Analysis input: {ROOT}")
    print(f"Figure output: {OUTPUT}")


if __name__ == "__main__":
    configure_paths()
    main()
