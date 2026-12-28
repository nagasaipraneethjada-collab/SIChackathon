"""Independently audit stored official DHF1K evaluation results."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = (
    Path(__file__).resolve().parents[1]
    / "results/common_evaluation"
)

REFERENCE = "spatial_salicon"
CANDIDATE = "spatial_temporal"

MODELS = (REFERENCE, CANDIDATE)

FRAME_METRICS = ("cc", "sim", "kl", "mse")
TEMPORAL_METRICS = (
    "raw_mc_error",
    "normalized_mc_error",
)

RTOL = 1e-8
ATOL = 1e-10

CHECKS = 0


def check(condition, message):
    global CHECKS
    if not condition:
        raise AssertionError(message)
    CHECKS += 1


def close(actual, expected, message):
    check(
        np.isclose(
            float(actual),
            float(expected),
            rtol=RTOL,
            atol=ATOL,
            equal_nan=False,
        ),
        f"{message}: actual={actual}, expected={expected}",
    )


def stats(values):
    values = np.asarray(values, dtype=np.float64)

    check(values.size > 0, "Empty metric values")
    check(np.isfinite(values).all(), "Nonfinite metric")

    return {
        "mean": values.mean(),
        "std": values.std(ddof=0),
        "min": values.min(),
        "max": values.max(),
    }


def verify_stats(row, values, label, prefix=""):
    for key, expected in stats(values).items():
        close(row[prefix + key], expected, f"{label}/{key}")


def select_row(table, **filters):
    mask = pd.Series(True, index=table.index)

    for column, value in filters.items():
        mask &= table[column].eq(value)

    rows = table.loc[mask]

    check(
        len(rows) == 1,
        f"Expected exactly one row: {filters}",
    )

    return rows.iloc[0]


def audit_group(folder, kind):
    temporal = kind == "temporal"

    if temporal:
        records = pd.read_csv(folder / "per_transition.csv")
        metrics = TEMPORAL_METRICS
        status = "temporal_status"
        reason = "temporal_exclusion_reason"
        identity = "transition_id"
        total_column = "total_transitions"
        common_column = "common_transitions"
        weighted = "transition_weighted"
        expected_total = 60173
        expected_valid = 60129
        expected_skipped = 44
        expected_per_video = 400
        expected_summary = 8
        expected_comparison = 4
    else:
        records = pd.read_csv(folder / "per_frame.csv")
        metrics = FRAME_METRICS
        status = "spatial_status"
        reason = "spatial_exclusion_reason"
        identity = "frame_id"
        total_column = "total_frames"
        common_column = "common_frames"
        weighted = "frame_weighted"
        expected_total = 60273
        expected_valid = 60273
        expected_skipped = 0
        expected_per_video = 800
        expected_summary = 16
        expected_comparison = 8

    per_video = pd.read_csv(folder / f"{kind}_per_video.csv")
    summary = pd.read_csv(folder / f"{kind}_summary.csv")
    comparison = pd.read_csv(folder / f"{kind}_comparison.csv")

    check(len(per_video) == expected_per_video, "Per-video rows")
    check(len(summary) == expected_summary, "Summary rows")
    check(len(comparison) == expected_comparison, "Comparison rows")

    check(
        set(records["model_name"]) == set(MODELS),
        "Model coverage",
    )

    valid_by_model = {}

    for model in MODELS:
        subset = records.loc[
            records["model_name"] == model
        ].copy()

        valid = subset.loc[subset[status] == "valid"].copy()
        skipped = subset.loc[subset[status] == "skipped"]

        check(len(subset) == expected_total, "Total records")
        check(len(valid) == expected_valid, "Valid records")
        check(len(skipped) == expected_skipped, "Skipped records")

        check(
            len(valid) + len(skipped) == len(subset),
            "Unexpected metric status",
        )

        check(
            valid[reason].isna().all(),
            "Valid record has exclusion reason",
        )

        check(
            not subset.duplicated(
                ["video_id", identity]
            ).any(),
            "Duplicate observation",
        )

        check(
            set(subset["video_id"]) == set(range(601, 701)),
            "Unexpected video IDs",
        )

        if temporal:
            check(
                skipped[reason].eq("scene_cut").all(),
                "Unexpected temporal exclusion",
            )

            check(
                skipped[list(metrics)].isna().all().all(),
                "Excluded transition contains metric value",
            )

            check(
                (
                    subset["current_frame_index"]
                    == subset["previous_frame_index"] + 1
                ).all(),
                "Nonadjacent transition",
            )

            check(
                skipped["is_scene_cut"].eq(True).all(),
                "Skipped transition is not a scene cut",
            )

            check(
                valid["is_scene_cut"].eq(False).all(),
                "Scene cut included in temporal metrics",
            )

            check(
                valid["has_flow"].eq(True).all(),
                "Valid transition missing optical flow",
            )

            check(
                valid["valid_pixels"].gt(0).all(),
                "No valid pixels",
            )

        else:
            for metric in ("nss", "fixation_auc", "sauc"):
                check(
                    subset[f"{metric}_status"]
                    .eq("not_requested").all(),
                    f"Unexpected {metric} status",
                )

                check(
                    subset[metric].isna().all(),
                    f"Unexpected {metric} value",
                )

        valid_by_model[model] = valid

        for metric in metrics:
            values = valid[metric].to_numpy()

            check(
                np.isfinite(values).all(),
                f"Nonfinite {metric}",
            )

            if metric == "cc":
                check(
                    ((values >= -1) & (values <= 1)).all(),
                    "CC outside range",
                )
            elif metric in ("sim", "mse"):
                check(
                    ((values >= 0) & (values <= 1)).all(),
                    f"{metric} outside range",
                )
            else:
                check(
                    (values >= 0).all(),
                    f"Negative {metric}",
                )

            video_means = []

            for video_id, group in subset.groupby("video_id"):
                good = group.loc[group[status] == "valid", metric]

                row = select_row(
                    per_video,
                    model_name=model,
                    video_id=video_id,
                    metric=metric,
                )

                label = f"{model}/{video_id}/{metric}"

                close(row[total_column], len(group), label)
                close(row["valid_count"], len(good), label)
                close(
                    row["skipped_count"],
                    len(group) - len(good),
                    label,
                )
                close(
                    row["valid_fraction"],
                    len(good) / len(group),
                    label,
                )

                if not temporal:
                    close(row["missing_count"], 0, label)
                    close(row["not_requested_count"], 0, label)

                verify_stats(row, good, label)
                video_means.append(good.mean())

            for aggregation, observations in (
                (weighted, values),
                ("video_weighted", video_means),
            ):
                row = select_row(
                    summary,
                    model_name=model,
                    metric=metric,
                    aggregation=aggregation,
                )

                label = f"{model}/{metric}/{aggregation}"

                close(row["total_videos"], 100, label)
                close(row["valid_videos"], 100, label)
                close(row[total_column], expected_total, label)
                close(row["valid_count"], expected_valid, label)
                close(row["skipped_count"], expected_skipped, label)
                close(
                    row["valid_fraction"],
                    expected_valid / expected_total,
                    label,
                )

                if not temporal:
                    close(row["missing_count"], 0, label)
                    close(row["not_requested_count"], 0, label)

                verify_stats(row, observations, label)

    # Independently match observations by their identities.

    keys = ["video_id", identity]

    paired = valid_by_model[REFERENCE][
        keys + list(metrics)
    ].merge(
        valid_by_model[CANDIDATE][keys + list(metrics)],
        on=keys,
        suffixes=("_reference", "_candidate"),
        validate="one_to_one",
    )

    check(len(paired) == expected_valid, "Paired coverage")

    for metric in metrics:
        ref = paired[f"{metric}_reference"]
        cand = paired[f"{metric}_candidate"]

        pair = pd.DataFrame({
            "video_id": paired["video_id"],
            "reference": ref,
            "candidate": cand,
            "difference": cand - ref,
        })

        direction = 1 if metric in ("cc", "sim") else -1

        for aggregation in (weighted, "video_weighted"):
            observations = (
                pair
                if aggregation == weighted
                else pair.groupby("video_id").mean()
            )

            row = select_row(
                comparison,
                reference_model=REFERENCE,
                candidate_model=CANDIDATE,
                metric=metric,
                aggregation=aggregation,
            )

            label = f"comparison/{metric}/{aggregation}"

            close(row[common_column], expected_valid, label)
            close(row["common_videos"], 100, label)

            for column in ("reference", "candidate", "difference"):
                verify_stats(
                    row,
                    observations[column],
                    label,
                    prefix=column + "_",
                )

            improvement = (
                direction * observations["difference"].mean()
            )

            relative = (
                100 * improvement
                / observations["reference"].mean()
            )

            close(row["absolute_improvement"], improvement, label)
            close(row["relative_improvement_pct"], relative, label)

            check(
                row["relative_improvement_status"] == "valid",
                f"Unexpected relative status: {label}",
            )

            if not temporal:
                close(row["metric_direction"], direction, label)

                preference = (
                    "higher_is_better"
                    if direction == 1
                    else "lower_is_better"
                )

                check(
                    row["metric_preference"] == preference,
                    f"Incorrect preference: {label}",
                )

            if abs(improvement) > 1e-8:
                expected_status = (
                    "improved" if improvement > 0 else "degraded"
                )

                check(
                    row["performance_status"] == expected_status,
                    f"Incorrect performance status: {label}",
                )

    if temporal:
        exclusions = pd.read_csv(
            folder / "temporal_exclusions.csv"
        )

        check(len(exclusions) == 2, "Exclusion rows")

        for model in MODELS:
            row = select_row(
                exclusions,
                model_name=model,
                exclusion_reason="scene_cut",
            )

            skipped = records.loc[
                (records["model_name"] == model)
                & (records[status] == "skipped")
            ]

            close(row["excluded_count"], len(skipped), model)
            close(
                row["affected_videos"],
                skipped["video_id"].nunique(),
                model,
            )
            close(
                row["fraction_of_transitions"],
                len(skipped) / expected_total,
                model,
            )
            close(row["fraction_of_skipped"], 1, model)

    baseline = valid_by_model[REFERENCE][
        keys + list(metrics)
    ].sort_values(keys).reset_index(drop=True)

    print(f"PASS: {kind} statistics and paired comparisons")

    return baseline, metrics


def main():
    baselines = {}
    completed = 0

    for group, prefix in (
        ("official_seeds", "official_seed"),
        ("official_v2_seeds", "official_v2_seed"),
    ):
        for seed in range(3):
            folder = ROOT / group / f"{prefix}{seed}"

            check(folder.is_dir(), f"Missing run: {folder}")

            print(f"\n===== {folder.name} =====")

            before = CHECKS

            for kind in ("frame", "temporal"):
                baseline, metrics = audit_group(folder, kind)

                if kind not in baselines:
                    baselines[kind] = baseline
                else:
                    reference = baselines[kind]

                    keys = [
                        c for c in baseline.columns
                        if c not in metrics
                    ]

                    check(
                        baseline[keys].equals(reference[keys]),
                        "Baseline identity mismatch",
                    )

                    for metric in metrics:
                        a = baseline[metric].to_numpy()
                        b = reference[metric].to_numpy()

                        max_diff = np.max(np.abs(a - b))

                        print(
                            f"Baseline {metric} maximum "
                            f"difference: {max_diff:.12g}"
                        )

                        check(
                            np.allclose(
                                a, b, rtol=1e-6, atol=1e-7
                            ),
                            f"Baseline mismatch: {metric}",
                        )

            completed += 1

            print(f"PASS: {folder.name}")
            print(f"Checks passed: {CHECKS - before}")

    check(completed == 6, "Incomplete audit")

    print("\n===== FINAL RESULT =====")
    print(f"Evaluation runs audited: {completed}")
    print(f"Total numerical checks passed: {CHECKS}")
    print("INDEPENDENT NUMERICAL AUDIT: PASS")


if __name__ == "__main__":
    main()
