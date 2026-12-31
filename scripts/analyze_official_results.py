"""Analyze independently audited DHF1K evaluation results."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = (
    Path(__file__).resolve().parents[1]
    / "results/common_evaluation"
)

OUTPUT = ROOT / "final_analysis"

REFERENCE = "spatial_salicon"
CANDIDATE = "spatial_temporal"

METRICS = (
    "cc",
    "sim",
    "kl",
    "mse",
    "raw_mc_error",
    "normalized_mc_error",
)

DIRECTIONS = {
    "cc": 1,
    "sim": 1,
    "kl": -1,
    "mse": -1,
    "raw_mc_error": -1,
    "normalized_mc_error": -1,
}

VERSIONS = {
    "V1": ("official_seeds", "official_seed"),
    "V2": ("official_v2_seeds", "official_v2_seed"),
}


def improvement(reference, candidate, metric):
    return DIRECTIONS[metric] * (candidate - reference)


def relative_improvement(reference, candidate, metric):
    if reference <= 1e-8:
        return np.nan

    return (
        100.0 * improvement(reference, candidate, metric)
        / reference
    )


def collect_results():
    seed_rows = []
    video_rows = []

    for version, (group, prefix) in VERSIONS.items():
        for seed in range(3):
            folder = ROOT / group / f"{prefix}{seed}"

            assert folder.is_dir(), f"Missing run: {folder}"

            for kind in ("frame", "temporal"):
                comparison = pd.read_csv(
                    folder / f"{kind}_comparison.csv"
                )

                per_video = pd.read_csv(
                    folder / f"{kind}_per_video.csv"
                )

                for row in comparison.itertuples(index=False):
                    seed_rows.append({
                        "version": version,
                        "seed": seed,
                        "metric": row.metric,
                        "aggregation": row.aggregation,
                        "spatial_mean": row.reference_mean,
                        "temporal_mean": row.candidate_mean,
                        "absolute_improvement":
                            row.absolute_improvement,
                        "relative_improvement_pct":
                            row.relative_improvement_pct,
                        "performance_status":
                            row.performance_status,
                        "common_videos": row.common_videos,
                    })

                paired = per_video.pivot(
                    index=["video_id", "metric"],
                    columns="model_name",
                    values="mean",
                ).reset_index()

                assert paired[
                    [REFERENCE, CANDIDATE]
                ].notna().all().all()

                for _, row in paired.iterrows():
                    metric = row["metric"]

                    delta = improvement(
                        row[REFERENCE],
                        row[CANDIDATE],
                        metric,
                    )

                    video_rows.append({
                        "version": version,
                        "seed": seed,
                        "video_id": int(row["video_id"]),
                        "metric": metric,
                        "spatial_mean": row[REFERENCE],
                        "temporal_mean": row[CANDIDATE],
                        "absolute_improvement": delta,
                        "improved": delta > 1e-8,
                        "degraded": delta < -1e-8,
                    })

            print(f"PASS: Collected {version} seed {seed}")

    seeds = pd.DataFrame(seed_rows)
    videos = pd.DataFrame(video_rows)

    assert len(seeds) == 72
    assert len(videos) == 3600

    assert not seeds.duplicated([
        "version", "seed", "metric", "aggregation"
    ]).any()

    assert not videos.duplicated([
        "version", "seed", "video_id", "metric"
    ]).any()

    return seeds, videos


def summarize_seeds(seeds):
    rows = []

    for keys, group in seeds.groupby(
        ["version", "metric", "aggregation"]
    ):
        version, metric, aggregation = keys

        assert len(group) == 3
        assert set(group["seed"]) == {0, 1, 2}
        assert group["spatial_mean"].nunique() == 1

        baseline = group["spatial_mean"].iloc[0]
        values = group["temporal_mean"]

        mean = values.mean()

        rows.append({
            "version": version,
            "metric": metric,
            "aggregation": aggregation,
            "seed_count": len(group),
            "spatial_mean": baseline,
            "temporal_mean": mean,
            "seed_std": values.std(ddof=1),
            "seed_min": values.min(),
            "seed_max": values.max(),
            "absolute_improvement":
                improvement(baseline, mean, metric),
            "relative_improvement_pct":
                relative_improvement(baseline, mean, metric),
            "relative_improvement_seed_std":
                group["relative_improvement_pct"].std(ddof=1),
            "improved_seeds": int(
                (group["absolute_improvement"] > 1e-8).sum()
            ),
            "degraded_seeds": int(
                (group["absolute_improvement"] < -1e-8).sum()
            ),
            "unchanged_seeds": int(
                (group["absolute_improvement"].abs() <= 1e-8).sum()
            ),
        })

    result = pd.DataFrame(rows)

    assert len(result) == 24

    return result


def compare_versions(summary):
    v1 = summary[summary["version"] == "V1"]
    v2 = summary[summary["version"] == "V2"]

    paired = v1.merge(
        v2,
        on=["metric", "aggregation"],
        suffixes=("_v1", "_v2"),
        validate="one_to_one",
    )

    assert len(paired) == 12

    rows = []

    for row in paired.itertuples(index=False):
        assert row.spatial_mean_v1 == row.spatial_mean_v2

        metric = row.metric

        rows.append({
            "metric": metric,
            "aggregation": row.aggregation,
            "spatial_mean": row.spatial_mean_v1,
            "v1_mean": row.temporal_mean_v1,
            "v1_seed_std": row.seed_std_v1,
            "v2_mean": row.temporal_mean_v2,
            "v2_seed_std": row.seed_std_v2,
            "v1_vs_spatial_pct":
                row.relative_improvement_pct_v1,
            "v2_vs_spatial_pct":
                row.relative_improvement_pct_v2,
            "v2_vs_v1_absolute":
                improvement(
                    row.temporal_mean_v1,
                    row.temporal_mean_v2,
                    metric,
                ),
            "v2_vs_v1_pct":
                relative_improvement(
                    row.temporal_mean_v1,
                    row.temporal_mean_v2,
                    metric,
                ),
            "v1_improved_seeds": row.improved_seeds_v1,
            "v2_improved_seeds": row.improved_seeds_v2,
        })

    return pd.DataFrame(rows)


def summarize_videos(videos):
    rows = []

    for keys, group in videos.groupby(
        ["version", "metric", "seed"]
    ):
        version, metric, seed = keys

        assert len(group) == 100

        improved = int(group["improved"].sum())
        degraded = int(group["degraded"].sum())

        rows.append({
            "version": version,
            "metric": metric,
            "seed": seed,
            "total_videos": 100,
            "improved_videos": improved,
            "degraded_videos": degraded,
            "unchanged_videos": 100 - improved - degraded,
            "improved_video_pct": improved,
            "mean_video_improvement":
                group["absolute_improvement"].mean(),
            "median_video_improvement":
                group["absolute_improvement"].median(),
        })

    result = pd.DataFrame(rows)

    assert len(result) == 36

    return result


def summarize_video_consistency(videos):
    rows = []

    for keys, group in videos.groupby(
        ["version", "metric"]
    ):
        version, metric = keys

        counts = group.groupby("video_id")["improved"].sum()

        assert len(counts) == 100

        row = {
            "version": version,
            "metric": metric,
            "total_videos": 100,
        }

        for count in range(4):
            row[f"improved_in_{count}_seeds"] = int(
                counts.eq(count).sum()
            )

        assert sum(
            row[f"improved_in_{count}_seeds"]
            for count in range(4)
        ) == 100

        rows.append(row)

    result = pd.DataFrame(rows)

    assert len(result) == 12

    return result


def print_table(title, table):
    print(f"\n===== {title} =====")

    print(
        table.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )


def main():
    seeds, videos = collect_results()

    summary = summarize_seeds(seeds)
    comparison = compare_versions(summary)
    video_summary = summarize_videos(videos)
    consistency = summarize_video_consistency(videos)

    primary = comparison[
        comparison["aggregation"] != "video_weighted"
    ]

    secondary = comparison[
        comparison["aggregation"] == "video_weighted"
    ]

    assert len(primary) == 6
    assert len(secondary) == 6

    print_table(
        "INDIVIDUAL SEED RESULTS",
        seeds[seeds["aggregation"] != "video_weighted"][
            [
                "version",
                "seed",
                "metric",
                "spatial_mean",
                "temporal_mean",
                "relative_improvement_pct",
            ]
        ],
    )

    print_table(
        "PRIMARY THREE-SEED COMPARISON",
        primary,
    )

    print_table(
        "VIDEO-WEIGHTED THREE-SEED COMPARISON",
        secondary,
    )

    print_table(
        "PER-VIDEO IMPROVEMENT COUNTS",
        video_summary[
            [
                "version",
                "metric",
                "seed",
                "improved_videos",
                "degraded_videos",
                "unchanged_videos",
            ]
        ],
    )

    print_table(
        "CROSS-SEED VIDEO CONSISTENCY",
        consistency,
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    tables = {
        "seed_results.csv": seeds,
        "three_seed_summary.csv": summary,
        "version_comparison.csv": comparison,
        "primary_comparison.csv": primary,
        "video_weighted_comparison.csv": secondary,
        "per_video_results.csv": videos,
        "per_video_improvement.csv": video_summary,
        "video_seed_consistency.csv": consistency,
    }

    print("\n===== GENERATED ANALYSIS FILES =====")

    for filename, table in tables.items():
        path = OUTPUT / filename

        table.to_csv(path, index=False)

        print(
            f"PASS: {filename}: "
            f"{len(table)} rows, "
            f"{len(table.columns)} columns"
        )

    print("\n===== FINAL RESULT =====")
    print("Evaluation versions: 2")
    print("Training seeds per version: 3")
    print("Validation videos: 100")
    print("Metrics analyzed: 6")
    print(f"Analysis tables generated: {len(tables)}")
    print("THREE-SEED COMPARATIVE ANALYSIS: PASS")


if __name__ == "__main__":
    main()
