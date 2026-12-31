"""Paired comparison of motion-compensated temporal errors."""

import math

import numpy as np
import pandas as pd

from evaluation.video.temporal_metrics import (
    TEMPORAL_METRIC_NAMES,
    TEMPORAL_ERROR_NAMES,
    TCC_METRIC_NAMES,
)

from evaluation.video.temporal_aggregation import (
    validate_transition_records,
    metric_status_column,
    validate_metric_names,
    summarize_values,
    is_missing,
)


MATCH_KEYS = (
    "video_id",
    "previous_frame_index",
    "current_frame_index",
)

SHARED_METADATA = (
    "transition_id",
    "previous_timestamp_seconds",
    "current_timestamp_seconds",
    "is_scene_cut",
    "has_flow",
    "flow_direction",
    "temporal_status",
    "temporal_exclusion_reason",
    "total_pixels",
    "in_bounds_pixels",
    "valid_pixels",
    "valid_pixel_fraction",
)

MATCHED_COLUMNS = (
    "reference_model",
    "candidate_model",
    "metric",
    *MATCH_KEYS,
    "transition_id",
    "reference_value",
    "candidate_value",
    "difference",
)

WEIGHTINGS = (
    "transition_weighted",
    "video_weighted",
)

SUMMARY_COLUMNS = (
    "reference_model",
    "candidate_model",
    "metric",
    "aggregation",
    "common_transitions",
    "common_videos",
    "reference_mean",
    "reference_std",
    "reference_min",
    "reference_max",
    "candidate_mean",
    "candidate_std",
    "candidate_min",
    "candidate_max",
    "difference_mean",
    "difference_std",
    "difference_min",
    "difference_max",
    "absolute_improvement",
    "relative_improvement_pct",
    "relative_improvement_status",
    "performance_status",
)

COVERAGE_COLUMNS = (
    "reference_model",
    "candidate_model",
    "reference_supplied_transitions",
    "candidate_supplied_transitions",
    "supplied_union_transitions",
    "supplied_common_transitions",
    "reference_absent_transitions",
    "candidate_absent_transitions",
    "reference_valid_transitions",
    "candidate_valid_transitions",
    "common_valid_transitions",
    "reference_only_valid_transitions",
    "candidate_only_valid_transitions",
    "valid_union_transitions",
    "common_fraction_reference",
    "common_fraction_candidate",
    "common_fraction_valid_union",
    "common_fraction_supplied_union",
    "common_valid_videos",
    "comparison_status",
)

REFERENCE_EPSILON = 1e-8
DIFFERENCE_EPSILON = 1e-12


def validate_model_pair(reference_model, candidate_model):
    for name in (reference_model, candidate_model):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Invalid model name.")

    if reference_model == candidate_model:
        raise ValueError("Models must be distinct.")


def metadata_equal(left, right):
    left_missing = is_missing(left)
    right_missing = is_missing(right)

    if left_missing or right_missing:
        return left_missing and right_missing

    return bool(left == right)


def prepare_pair(records, reference_model, candidate_model):
    """Validate records and align shared transition identities."""

    validate_model_pair(reference_model, candidate_model)

    df = validate_transition_records(records)

    reference = df.loc[
        df["model_name"].eq(reference_model)
    ].copy()

    candidate = df.loc[
        df["model_name"].eq(candidate_model)
    ].copy()

    if reference.empty or candidate.empty:
        raise ValueError("Both models must have supplied records.")

    common = reference.merge(
        candidate,
        on=list(MATCH_KEYS),
        how="inner",
        suffixes=("_reference", "_candidate"),
        validate="one_to_one",
    )

    common = common.sort_values(
        list(MATCH_KEYS)
    ).reset_index(drop=True)

    for record in common.to_dict(orient="records"):
        for key in SHARED_METADATA:
            left = record[f"{key}_reference"]
            right = record[f"{key}_candidate"]

            if not metadata_equal(left, right):
                identity = tuple(
                    record[k] for k in MATCH_KEYS
                )

                raise ValueError(
                    f"Shared metadata mismatch: "
                    f"{key}, transition {identity}."
                )

    return reference, candidate, common


def _matched(common, reference_model, candidate_model, names):
    rows = []

    for metric in names:
        status_column = metric_status_column(metric)

        valid = common.loc[
            common[f"{status_column}_reference"].eq("valid")
            & common[f"{status_column}_candidate"].eq("valid")
        ]
        for record in valid.to_dict(orient="records"):
            reference_value = float(
                record[f"{metric}_reference"]
            )

            candidate_value = float(
                record[f"{metric}_candidate"]
            )

            row = {
                "reference_model": reference_model,
                "candidate_model": candidate_model,
                "metric": metric,
            }

            row.update({
                key: int(record[key])
                for key in MATCH_KEYS
            })

            row.update({
                "transition_id": (
                    record["transition_id_reference"]
                ),
                "reference_value": reference_value,
                "candidate_value": candidate_value,
                "difference": (
                    candidate_value - reference_value
                ),
            })

            rows.append(row)

    return pd.DataFrame(rows, columns=MATCHED_COLUMNS)


def match_common_valid_transitions(
    records,
    reference_model,
    candidate_model,
    metric_names=TEMPORAL_ERROR_NAMES,
):
    names = validate_metric_names(metric_names)

    _, _, common = prepare_pair(
        records,
        reference_model,
        candidate_model,
    )

    return _matched(
        common,
        reference_model,
        candidate_model,
        names,
    )


def improvement_statistics(
    reference_mean,
    difference_mean,
    metric="raw_mc_error",
):
    """Positive improvement means lower candidate error."""

    if math.isnan(reference_mean) or math.isnan(difference_mean):
        return {
            "absolute_improvement": float("nan"),
            "relative_improvement_pct": float("nan"),
            "relative_improvement_status": "no_common_support",
            "performance_status": "unavailable",
        }

    if metric == "gt_tcc":
        return {
            "absolute_improvement": float("nan"),
            "relative_improvement_pct": float("nan"),
            "relative_improvement_status": "reference_only",
            "performance_status": "reference_only",
        }

    improvement = (
        difference_mean
        if metric == "tcc"
        else -difference_mean
    )

    if abs(improvement) <= DIFFERENCE_EPSILON:
        performance = "unchanged"
    elif improvement > 0:
        performance = "improved"
    else:
        performance = "degraded"

    relative = float("nan")

    if metric == "tcc":
        return {
            "absolute_improvement": improvement,
            "relative_improvement_pct": relative,
            "relative_improvement_status": (
                "not_applicable_correlation"
            ),
            "performance_status": performance,
        }

    if reference_mean == 0:
        status = "zero_reference"

    elif reference_mean <= REFERENCE_EPSILON:
        status = "near_zero_reference"

    else:
        relative = improvement / reference_mean * 100

        if math.isfinite(relative):
            status = "valid"
        else:
            relative = float("nan")
            status = "nonfinite_relative_improvement"

    return {
        "absolute_improvement": improvement,
        "relative_improvement_pct": relative,
        "relative_improvement_status": status,
        "performance_status": performance,
    }


def compare_temporal_models(
    records,
    reference_model,
    candidate_model,
    metric_names=TEMPORAL_ERROR_NAMES,
):
    """Calculate paired statistics under both weightings."""

    names = validate_metric_names(metric_names)

    matched = match_common_valid_transitions(
        records,
        reference_model,
        candidate_model,
        names,
    )

    rows = []

    value_columns = [
        "reference_value",
        "candidate_value",
        "difference",
    ]

    for metric in names:
        group = matched.loc[
            matched["metric"].eq(metric)
        ]

        video_means = group.groupby(
            "video_id",
            sort=True,
        )[value_columns].mean()

        for weighting, values in (
            ("transition_weighted", group),
            ("video_weighted", video_means),
        ):
            row = {
                "reference_model": reference_model,
                "candidate_model": candidate_model,
                "metric": metric,
                "aggregation": weighting,
                "common_transitions": len(group),
                "common_videos": int(
                    group["video_id"].nunique()
                ),
            }

            for prefix, column in (
                ("reference", "reference_value"),
                ("candidate", "candidate_value"),
                ("difference", "difference"),
            ):
                stats = summarize_values(
                    values[column].to_numpy(
                        dtype=np.float64
                    )
                )

                row.update({
                    f"{prefix}_{key}": value
                    for key, value in stats.items()
                })

            row.update(
                improvement_statistics(
                    row["reference_mean"],
                    row["difference_mean"],
                    metric=metric,
                )
            )

            rows.append(row)

    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def _identity_set(df):
    return set(
        df.loc[:, list(MATCH_KEYS)].itertuples(
            index=False,
            name=None,
        )
    )


def _fraction(numerator, denominator):
    if denominator == 0:
        return float("nan")

    return numerator / denominator


def compare_temporal_coverage(
    records,
    reference_model,
    candidate_model,
):
    """Report overlap relative to supplied transitions."""

    reference, candidate, _ = prepare_pair(
        records,
        reference_model,
        candidate_model,
    )

    ref_supplied = _identity_set(reference)
    cand_supplied = _identity_set(candidate)

    ref_valid = _identity_set(
        reference.loc[
            reference["temporal_status"].eq("valid")
        ]
    )

    cand_valid = _identity_set(
        candidate.loc[
            candidate["temporal_status"].eq("valid")
        ]
    )

    supplied_union = ref_supplied | cand_supplied
    supplied_common = ref_supplied & cand_supplied

    valid_union = ref_valid | cand_valid
    common_valid = ref_valid & cand_valid

    n_common = len(common_valid)

    if not ref_valid and not cand_valid:
        status = "both_unavailable"

    elif not ref_valid:
        status = "reference_unavailable"

    elif not cand_valid:
        status = "candidate_unavailable"

    elif not common_valid:
        status = "no_common_support"

    elif common_valid == supplied_union:
        status = "complete"

    else:
        status = "partial"

    row = {
        "reference_model": reference_model,
        "candidate_model": candidate_model,
        "reference_supplied_transitions": len(ref_supplied),
        "candidate_supplied_transitions": len(cand_supplied),
        "supplied_union_transitions": len(supplied_union),
        "supplied_common_transitions": len(supplied_common),
        "reference_absent_transitions": len(
            supplied_union - ref_supplied
        ),
        "candidate_absent_transitions": len(
            supplied_union - cand_supplied
        ),
        "reference_valid_transitions": len(ref_valid),
        "candidate_valid_transitions": len(cand_valid),
        "common_valid_transitions": n_common,
        "reference_only_valid_transitions": len(
            ref_valid - cand_valid
        ),
        "candidate_only_valid_transitions": len(
            cand_valid - ref_valid
        ),
        "valid_union_transitions": len(valid_union),
        "common_fraction_reference": _fraction(
            n_common, len(ref_valid)
        ),
        "common_fraction_candidate": _fraction(
            n_common, len(cand_valid)
        ),
        "common_fraction_valid_union": _fraction(
            n_common, len(valid_union)
        ),
        "common_fraction_supplied_union": _fraction(
            n_common, len(supplied_union)
        ),
        "common_valid_videos": len({
            identity[0] for identity in common_valid
        }),
        "comparison_status": status,
    }

    return pd.DataFrame([row], columns=COVERAGE_COLUMNS)
