"""Paired model comparison for video saliency evaluation."""

from types import MappingProxyType

from evaluation.video.aggregation import (
    FRAME_METRICS,
    validate_metric_names,
)


# Comparison contracts and metric directions.

METRIC_DIRECTIONS = MappingProxyType({
    "cc": 1,
    "sim": 1,
    "kl": -1,
    "mse": -1,
    "nss": 1,
    "fixation_auc": 1,
    "sauc": 1,
})

COMPARISON_WEIGHTINGS = (
    "frame_weighted",
    "video_weighted",
)

COMMON_FRAME_IDENTITY_COLUMNS = (
    "video_id",
    "frame_index",
)


def get_metric_direction(metric):
    """Return +1 for higher-is-better and -1 otherwise."""

    if not isinstance(metric, str):
        raise TypeError("metric must be a string")

    if metric not in METRIC_DIRECTIONS:
        raise ValueError(
            f"Unsupported comparison metric: {metric!r}"
        )

    return METRIC_DIRECTIONS[metric]


def get_metric_preference(metric):
    """Return the preferred optimization direction."""

    direction = get_metric_direction(metric)

    return (
        "higher_is_better"
        if direction == 1
        else "lower_is_better"
    )


def validate_model_pair(reference_model, candidate_model):
    """Validate two distinct, nonempty model identifiers."""

    for name, value in (
        ("reference_model", reference_model),
        ("candidate_model", candidate_model),
    ):

        if not isinstance(value, str):
            raise TypeError(
                f"{name} must be a string"
            )

        if not value.strip():
            raise ValueError(
                f"{name} must not be empty"
            )

    if reference_model == candidate_model:
        raise ValueError(
            "Reference and candidate models must differ"
        )

    return reference_model, candidate_model


def validate_comparison_weighting(weighting):
    """Validate the requested comparison weighting."""

    if not isinstance(weighting, str):
        raise TypeError(
            "weighting must be a string"
        )

    if weighting not in COMPARISON_WEIGHTINGS:
        raise ValueError(
            f"Unsupported comparison weighting: {weighting!r}"
        )

    return weighting


def validate_comparison_request(
    reference_model,
    candidate_model,
    requested_metrics,
    weighting="frame_weighted",
):
    """Validate and normalize a paired comparison request."""

    reference_model, candidate_model = validate_model_pair(
        reference_model,
        candidate_model,
    )

    metrics = validate_metric_names(requested_metrics)

    weighting = validate_comparison_weighting(weighting)

    for metric in metrics:
        get_metric_direction(metric)

    return {
        "reference_model": reference_model,
        "candidate_model": candidate_model,
        "requested_metrics": metrics,
        "weighting": weighting,
    }


# Common valid frame matching.

import numpy as np
import pandas as pd

from evaluation.video.aggregation import (
    METRIC_STATUS_COLUMNS,
    validate_frame_records,
)


MATCHED_FRAME_COLUMNS = (
    "reference_model",
    "candidate_model",
    "metric",
    "video_id",
    "frame_index",
    "frame_id",
    "reference_value",
    "candidate_value",
    "difference",
)

MATCHED_FRAME_DTYPES = MappingProxyType({
    "reference_model": "str",
    "candidate_model": "str",
    "metric": "str",
    "video_id": "int64",
    "frame_index": "int64",
    "frame_id": "str",
    "reference_value": "float64",
    "candidate_value": "float64",
    "difference": "float64",
})


def prepare_comparison_records(
    records,
    reference_model,
    candidate_model,
    requested_metrics,
):
    """Validate records and retain the requested model pair."""

    request = validate_comparison_request(
        reference_model,
        candidate_model,
        requested_metrics,
    )

    validated = validate_frame_records(
        records,
        requested_metrics=request["requested_metrics"],
    )

    available_models = set(
        validated["model_name"]
    )

    missing_models = [
        model
        for model in (
            reference_model,
            candidate_model,
        )
        if model not in available_models
    ]

    if missing_models:
        raise ValueError(
            f"Requested models not found: {missing_models!r}"
        )

    selected = validated.loc[
        validated["model_name"].isin(
            [reference_model, candidate_model]
        )
    ].copy()

    return selected.reset_index(drop=True)


def match_common_valid_frames(
    records,
    reference_model,
    candidate_model,
    requested_metrics,
):
    """Return metric-specific paired valid frame records."""

    request = validate_comparison_request(
        reference_model,
        candidate_model,
        requested_metrics,
    )

    metrics = request["requested_metrics"]

    selected = prepare_comparison_records(
        records,
        reference_model,
        candidate_model,
        metrics,
    )

    reference = selected.loc[
        selected["model_name"].eq(reference_model)
    ]

    candidate = selected.loc[
        selected["model_name"].eq(candidate_model)
    ]

    identity = list(
        COMMON_FRAME_IDENTITY_COLUMNS
    )

    matched_groups = []

    for metric in metrics:

        status_column = METRIC_STATUS_COLUMNS[metric]

        reference_valid = reference.loc[
            reference[status_column].eq("valid"),
            identity + [metric],
        ].rename(
            columns={metric: "reference_value"}
        )

        candidate_valid = candidate.loc[
            candidate[status_column].eq("valid"),
            identity + [metric],
        ].rename(
            columns={metric: "candidate_value"}
        )

        matched = reference_valid.merge(
            candidate_valid,
            on=identity,
            how="inner",
            validate="one_to_one",
            sort=True,
        )

        if matched.empty:
            continue

        matched["reference_value"] = matched[
            "reference_value"
        ].astype("float64")

        matched["candidate_value"] = matched[
            "candidate_value"
        ].astype("float64")

        matched["difference"] = (
            matched["candidate_value"]
            - matched["reference_value"]
        )

        if not np.isfinite(
            matched[
                [
                    "reference_value",
                    "candidate_value",
                    "difference",
                ]
            ].to_numpy(dtype=np.float64)
        ).all():
            raise ValueError(
                "Matched metric values must be finite"
            )

        matched["reference_model"] = reference_model
        matched["candidate_model"] = candidate_model
        matched["metric"] = metric

        matched["frame_id"] = [
            f"{int(video_id):04d}_{int(frame_index):06d}"
            for video_id, frame_index in matched[
                identity
            ].itertuples(index=False, name=None)
        ]

        matched = matched.sort_values(
            identity
        ).reset_index(drop=True)

        matched_groups.append(
            matched.loc[
                :, list(MATCHED_FRAME_COLUMNS)
            ]
        )

    if matched_groups:

        result = pd.concat(
            matched_groups,
            ignore_index=True,
        )

    else:

        result = pd.DataFrame(
            columns=MATCHED_FRAME_COLUMNS
        )

    result = result.astype(
        dict(MATCHED_FRAME_DTYPES)
    )

    if result.duplicated(
        subset=[
            "reference_model",
            "candidate_model",
            "metric",
            *identity,
        ]
    ).any():
        raise RuntimeError(
            "Duplicate matched frame identities"
        )

    return result


# Paired frame-weighted comparison.

from evaluation.video.aggregation import summarize_values


PAIRED_SUMMARY_COLUMNS = (
    "reference_model",
    "candidate_model",
    "metric",
    "aggregation",
    "metric_preference",
    "common_frames",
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
)

PAIRED_SUMMARY_DTYPES = MappingProxyType({
    "reference_model": "str",
    "candidate_model": "str",
    "metric": "str",
    "aggregation": "str",
    "metric_preference": "str",
    "common_frames": "int64",
    "common_videos": "int64",
    "reference_mean": "float64",
    "reference_std": "float64",
    "reference_min": "float64",
    "reference_max": "float64",
    "candidate_mean": "float64",
    "candidate_std": "float64",
    "candidate_min": "float64",
    "candidate_max": "float64",
    "difference_mean": "float64",
    "difference_std": "float64",
    "difference_min": "float64",
    "difference_max": "float64",
})


def compare_frame_weighted(
    records,
    reference_model,
    candidate_model,
    requested_metrics,
):
    """Compare models using equally weighted common valid frames."""

    request = validate_comparison_request(
        reference_model,
        candidate_model,
        requested_metrics,
        weighting="frame_weighted",
    )

    metrics = request["requested_metrics"]

    matched = match_common_valid_frames(
        records,
        reference_model,
        candidate_model,
        metrics,
    )

    rows = []

    for metric in metrics:

        group = matched.loc[
            matched["metric"].eq(metric)
        ]

        row = {
            "reference_model": reference_model,
            "candidate_model": candidate_model,
            "metric": metric,
            "aggregation": "frame_weighted",
            "metric_preference": get_metric_preference(metric),
            "common_frames": int(len(group)),
            "common_videos": int(
                group["video_id"].nunique()
            ),
        }

        for prefix, column in (
            ("reference", "reference_value"),
            ("candidate", "candidate_value"),
            ("difference", "difference"),
        ):

            values = group[column].to_numpy(
                dtype=np.float64
            )

            statistics = summarize_values(values)

            row.update({
                f"{prefix}_{name}": value
                for name, value in statistics.items()
            })

        rows.append(row)

    result = pd.DataFrame.from_records(
        rows,
        columns=PAIRED_SUMMARY_COLUMNS,
    ).astype(
        dict(PAIRED_SUMMARY_DTYPES)
    )

    return result


# Paired video-weighted comparison.


def compare_video_weighted(
    records,
    reference_model,
    candidate_model,
    requested_metrics,
):
    """Compare models using equally weighted common-support video means."""

    request = validate_comparison_request(
        reference_model,
        candidate_model,
        requested_metrics,
        weighting="video_weighted",
    )

    metrics = request["requested_metrics"]

    matched = match_common_valid_frames(
        records,
        reference_model,
        candidate_model,
        metrics,
    )

    value_columns = [
        "reference_value",
        "candidate_value",
        "difference",
    ]

    rows = []

    for metric in metrics:

        group = matched.loc[
            matched["metric"].eq(metric)
        ]

        video_means = group.groupby(
            "video_id",
            sort=True,
        )[value_columns].mean()

        common_frames = int(len(group))
        common_videos = int(len(video_means))

        if common_videos != group["video_id"].nunique():
            raise RuntimeError(
                "Inconsistent common video count"
            )

        row = {
            "reference_model": reference_model,
            "candidate_model": candidate_model,
            "metric": metric,
            "aggregation": "video_weighted",
            "metric_preference": get_metric_preference(metric),
            "common_frames": common_frames,
            "common_videos": common_videos,
        }

        for prefix, column in (
            ("reference", "reference_value"),
            ("candidate", "candidate_value"),
            ("difference", "difference"),
        ):

            values = video_means[column].to_numpy(
                dtype=np.float64
            )

            statistics = summarize_values(values)

            row.update({
                f"{prefix}_{name}": value
                for name, value in statistics.items()
            })

        rows.append(row)

    result = pd.DataFrame.from_records(
        rows,
        columns=PAIRED_SUMMARY_COLUMNS,
    ).astype(
        dict(PAIRED_SUMMARY_DTYPES)
    )

    return result


# Direction-adjusted improvement statistics.

RELATIVE_IMPROVEMENT_EPSILON = 1e-8
PERFORMANCE_EQUALITY_TOLERANCE = 1e-12

IMPROVEMENT_COLUMNS = (
    "metric_direction",
    "absolute_improvement",
    "relative_improvement_pct",
    "relative_improvement_status",
    "performance_status",
)

IMPROVEMENT_SUMMARY_COLUMNS = (
    PAIRED_SUMMARY_COLUMNS + IMPROVEMENT_COLUMNS
)

IMPROVEMENT_SUMMARY_DTYPES = MappingProxyType({
    **dict(PAIRED_SUMMARY_DTYPES),
    "metric_direction": "int64",
    "absolute_improvement": "float64",
    "relative_improvement_pct": "float64",
    "relative_improvement_status": "str",
    "performance_status": "str",
})


def add_improvement_statistics(summary):
    """Extend paired summaries with direction-adjusted improvements."""

    if not isinstance(summary, pd.DataFrame):
        raise TypeError("summary must be a pandas DataFrame")

    if summary.columns.has_duplicates:
        raise ValueError("Duplicate summary columns")

    if set(summary.columns) != set(PAIRED_SUMMARY_COLUMNS):
        raise ValueError("Invalid paired summary schema")

    result = summary.loc[
        :, list(PAIRED_SUMMARY_COLUMNS)
    ].copy(deep=True)

    identity_columns = [
        "reference_model",
        "candidate_model",
        "metric",
        "aggregation",
    ]

    if result.duplicated(identity_columns).any():
        raise ValueError("Duplicate comparison identity")

    stat_columns = [
        f"{prefix}_{statistic}"
        for prefix in ("reference", "candidate", "difference")
        for statistic in ("mean", "std", "min", "max")
    ]

    additions = []

    for row in result.to_dict(orient="records"):

        metric = row["metric"]

        validate_comparison_request(
            row["reference_model"],
            row["candidate_model"],
            (metric,),
            weighting=row["aggregation"],
        )

        direction = get_metric_direction(metric)

        if row["metric_preference"] != get_metric_preference(metric):
            raise ValueError("Inconsistent metric preference")

        common_frames = row["common_frames"]
        common_videos = row["common_videos"]

        for count in (common_frames, common_videos):
            if (
                isinstance(count, (bool, np.bool_))
                or not isinstance(count, (int, np.integer))
                or count < 0
            ):
                raise ValueError("Invalid common support count")

        if common_videos > common_frames:
            raise ValueError("Common videos exceed common frames")

        if (common_frames == 0) != (common_videos == 0):
            raise ValueError("Inconsistent common support counts")

        entry = {
            "metric_direction": direction,
            "absolute_improvement": np.nan,
            "relative_improvement_pct": np.nan,
            "relative_improvement_status": "no_common_support",
            "performance_status": "unavailable",
        }

        if common_frames == 0:

            if not all(pd.isna(row[c]) for c in stat_columns):
                raise ValueError(
                    "Unavailable comparison contains statistics"
                )

            additions.append(entry)
            continue

        for column in stat_columns:

            value = row[column]

            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(
                    value,
                    (int, float, np.integer, np.floating),
                )
                or not np.isfinite(value)
            ):
                raise ValueError(
                    f"Invalid comparison statistic: {column}"
                )

        for prefix in ("reference", "candidate", "difference"):

            if row[f"{prefix}_std"] < 0:
                raise ValueError("Negative standard deviation")

            if (
                row[f"{prefix}_min"]
                > row[f"{prefix}_mean"] + 1e-12
                or row[f"{prefix}_mean"]
                > row[f"{prefix}_max"] + 1e-12
            ):
                raise ValueError("Inconsistent summary statistics")

        reference = float(row["reference_mean"])
        candidate = float(row["candidate_mean"])
        difference = float(row["difference_mean"])

        if not np.isclose(
            difference,
            candidate - reference,
            rtol=1e-10,
            atol=1e-12,
        ):
            raise ValueError("Inconsistent paired difference")

        improvement = float(direction * difference)

        if not np.isfinite(improvement):
            raise ValueError("Nonfinite absolute improvement")

        entry["absolute_improvement"] = improvement

        if abs(improvement) <= PERFORMANCE_EQUALITY_TOLERANCE:
            entry["performance_status"] = "unchanged"
        elif improvement > 0:
            entry["performance_status"] = "improved"
        else:
            entry["performance_status"] = "degraded"

        if reference < 0:

            entry["relative_improvement_status"] = (
                "negative_reference"
            )

        elif reference == 0:

            entry["relative_improvement_status"] = (
                "zero_reference"
            )

        elif reference <= RELATIVE_IMPROVEMENT_EPSILON:

            entry["relative_improvement_status"] = (
                "near_zero_reference"
            )

        else:

            relative = float(
                improvement / reference * 100.0
            )

            if np.isfinite(relative):

                entry["relative_improvement_pct"] = relative
                entry["relative_improvement_status"] = "valid"

            else:

                entry["relative_improvement_status"] = (
                    "nonfinite_relative_improvement"
                )

        additions.append(entry)

    extra = pd.DataFrame.from_records(
        additions,
        columns=IMPROVEMENT_COLUMNS,
    )

    extended = pd.concat(
        [result.reset_index(drop=True), extra],
        axis=1,
    )

    return extended.loc[
        :, list(IMPROVEMENT_SUMMARY_COLUMNS)
    ].astype(
        dict(IMPROVEMENT_SUMMARY_DTYPES)
    )


# Pairwise comparison coverage.

COMPARISON_COVERAGE_COLUMNS = (
    "reference_model",
    "candidate_model",
    "metric",
    "reference_supplied_frames",
    "candidate_supplied_frames",
    "supplied_union_frames",
    "supplied_common_frames",
    "reference_absent_frames",
    "candidate_absent_frames",
    "reference_valid_frames",
    "candidate_valid_frames",
    "reference_skipped_frames",
    "candidate_skipped_frames",
    "common_valid_frames",
    "valid_union_frames",
    "reference_only_valid_frames",
    "candidate_only_valid_frames",
    "neither_valid_frames",
    "common_fraction_reference",
    "common_fraction_candidate",
    "common_fraction_valid_union",
    "common_fraction_supplied_union",
    "supplied_union_videos",
    "reference_valid_videos",
    "candidate_valid_videos",
    "valid_union_videos",
    "common_valid_videos",
    "comparison_status",
)

COMPARISON_COVERAGE_DTYPES = MappingProxyType({
    column: (
        "str"
        if column in (
            "reference_model",
            "candidate_model",
            "metric",
            "comparison_status",
        )
        else "float64"
        if column.startswith("common_fraction_")
        else "int64"
    )
    for column in COMPARISON_COVERAGE_COLUMNS
})


def _coverage_fraction(numerator, denominator):
    """Return a coverage fraction without fabricating zero denominators."""

    if numerator < 0 or denominator < 0:
        raise ValueError("Negative coverage count")

    if numerator > denominator:
        raise ValueError("Coverage numerator exceeds denominator")

    if denominator == 0:
        return np.nan

    return float(numerator / denominator)


def _frame_identity_set(group):
    """Extract unique video and frame identities."""

    return set(
        group[
            list(COMMON_FRAME_IDENTITY_COLUMNS)
        ].itertuples(index=False, name=None)
    )


def _video_identity_set(frame_keys):
    """Extract video identities from frame identity pairs."""

    return {video_id for video_id, _ in frame_keys}


def compare_coverage(
    records,
    reference_model,
    candidate_model,
    requested_metrics,
):
    """Report metric-specific pairwise evaluation coverage."""

    request = validate_comparison_request(
        reference_model,
        candidate_model,
        requested_metrics,
    )

    metrics = request["requested_metrics"]

    prepared = prepare_comparison_records(
        records,
        reference_model,
        candidate_model,
        metrics,
    )

    reference = prepared.loc[
        prepared["model_name"].eq(reference_model)
    ]

    candidate = prepared.loc[
        prepared["model_name"].eq(candidate_model)
    ]

    reference_supplied = _frame_identity_set(reference)
    candidate_supplied = _frame_identity_set(candidate)

    supplied_union = reference_supplied | candidate_supplied
    supplied_common = reference_supplied & candidate_supplied

    rows = []

    for metric in metrics:

        status_column = METRIC_STATUS_COLUMNS[metric]

        reference_valid = _frame_identity_set(
            reference.loc[
                reference[status_column].eq("valid")
            ]
        )

        candidate_valid = _frame_identity_set(
            candidate.loc[
                candidate[status_column].eq("valid")
            ]
        )

        reference_skipped = _frame_identity_set(
            reference.loc[
                reference[status_column].eq("skipped")
            ]
        )

        candidate_skipped = _frame_identity_set(
            candidate.loc[
                candidate[status_column].eq("skipped")
            ]
        )

        common = reference_valid & candidate_valid
        valid_union = reference_valid | candidate_valid

        reference_only = reference_valid - candidate_valid
        candidate_only = candidate_valid - reference_valid

        neither = supplied_union - valid_union

        if (
            reference_valid | reference_skipped
        ) != reference_supplied:
            raise RuntimeError(
                "Inconsistent reference coverage"
            )

        if (
            candidate_valid | candidate_skipped
        ) != candidate_supplied:
            raise RuntimeError(
                "Inconsistent candidate coverage"
            )

        if reference_valid & reference_skipped:
            raise RuntimeError(
                "Overlapping reference metric statuses"
            )

        if candidate_valid & candidate_skipped:
            raise RuntimeError(
                "Overlapping candidate metric statuses"
            )

        if (
            len(common)
            + len(reference_only)
            + len(candidate_only)
            + len(neither)
            != len(supplied_union)
        ):
            raise RuntimeError(
                "Inconsistent coverage partition"
            )

        if not reference_valid and not candidate_valid:
            status = "both_unavailable"

        elif not reference_valid:
            status = "reference_unavailable"

        elif not candidate_valid:
            status = "candidate_unavailable"

        elif not common:
            status = "no_common_support"

        elif common == supplied_union:
            status = "complete"

        else:
            status = "partial"

        row = {
            "reference_model": reference_model,
            "candidate_model": candidate_model,
            "metric": metric,

            "reference_supplied_frames": len(reference_supplied),
            "candidate_supplied_frames": len(candidate_supplied),

            "supplied_union_frames": len(supplied_union),
            "supplied_common_frames": len(supplied_common),

            "reference_absent_frames": len(
                supplied_union - reference_supplied
            ),

            "candidate_absent_frames": len(
                supplied_union - candidate_supplied
            ),

            "reference_valid_frames": len(reference_valid),
            "candidate_valid_frames": len(candidate_valid),

            "reference_skipped_frames": len(reference_skipped),
            "candidate_skipped_frames": len(candidate_skipped),

            "common_valid_frames": len(common),
            "valid_union_frames": len(valid_union),

            "reference_only_valid_frames": len(reference_only),
            "candidate_only_valid_frames": len(candidate_only),

            "neither_valid_frames": len(neither),

            "common_fraction_reference": _coverage_fraction(
                len(common), len(reference_valid)
            ),

            "common_fraction_candidate": _coverage_fraction(
                len(common), len(candidate_valid)
            ),

            "common_fraction_valid_union": _coverage_fraction(
                len(common), len(valid_union)
            ),

            "common_fraction_supplied_union": _coverage_fraction(
                len(common), len(supplied_union)
            ),

            "supplied_union_videos": len(
                _video_identity_set(supplied_union)
            ),

            "reference_valid_videos": len(
                _video_identity_set(reference_valid)
            ),

            "candidate_valid_videos": len(
                _video_identity_set(candidate_valid)
            ),

            "valid_union_videos": len(
                _video_identity_set(valid_union)
            ),

            "common_valid_videos": len(
                _video_identity_set(common)
            ),

            "comparison_status": status,
        }

        rows.append(row)

    return pd.DataFrame.from_records(
        rows,
        columns=COMPARISON_COVERAGE_COLUMNS,
    ).astype(
        dict(COMPARISON_COVERAGE_DTYPES)
    )
