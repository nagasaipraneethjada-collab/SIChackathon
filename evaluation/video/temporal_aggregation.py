"""Validation and aggregation of temporal evaluation records."""

import math
import numbers

import numpy as np
import pandas as pd

from evaluation.video.temporal_metrics import (
    TEMPORAL_METRIC_NAMES,
    TEMPORAL_ERROR_NAMES,
    TCC_METRIC_NAMES,
    TEMPORAL_SIZE,
)

from evaluation.video.transition_records import (
    TRANSITION_RECORD_COLUMNS,
)


TOTAL_PIXELS = TEMPORAL_SIZE[0] * TEMPORAL_SIZE[1]

IDENTITY_COLUMNS = (
    "model_name",
    "video_id",
    "previous_frame_index",
    "current_frame_index",
)

EXCLUSION_REASONS = (
    "scene_cut",
    "missing_flow",
    "no_in_bounds_pixels",
    "no_photometrically_valid_pixels",
    "insufficient_valid_pixels",
)

STAT_COLUMNS = (
    "mean",
    "std",
    "min",
    "max",
)

COUNT_COLUMNS = (
    "total_transitions",
    "valid_count",
    "skipped_count",
    "valid_fraction",
)

PER_VIDEO_COLUMNS = (
    "model_name",
    "video_id",
    "metric",
) + COUNT_COLUMNS + STAT_COLUMNS

SUMMARY_COLUMNS = (
    "model_name",
    "metric",
    "aggregation",
    "total_videos",
    "valid_videos",
) + COUNT_COLUMNS + STAT_COLUMNS

EXCLUSION_COLUMNS = (
    "model_name",
    "exclusion_reason",
    "excluded_count",
    "affected_videos",
    "fraction_of_transitions",
    "fraction_of_skipped",
)


def is_missing(value):
    if not pd.api.types.is_scalar(value):
        raise TypeError("Record values must be scalar.")

    return bool(pd.isna(value))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_integer(value):
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, numbers.Integral)
    )


def is_boolean(value):
    return isinstance(value, (bool, np.bool_))


def finite_number(value):
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, numbers.Real)
        and math.isfinite(float(value))
    )


def validate_metric_names(metric_names):
    require(
        isinstance(metric_names, (list, tuple))
        and len(metric_names) > 0,
        "Metric names must be a nonempty list or tuple.",
    )

    for metric in metric_names:
        require(
            isinstance(metric, str)
            and metric in TEMPORAL_METRIC_NAMES,
            f"Unsupported temporal metric: {metric}",
        )

    require(
        len(set(metric_names)) == len(metric_names),
        "Duplicate temporal metrics.",
    )

    return tuple(metric_names)


def validate_transition_record(record):
    """Validate one transition record and its metric semantics."""

    require(
        set(record) == set(TRANSITION_RECORD_COLUMNS),
        "Unexpected transition record fields.",
    )

    model = record["model_name"]
    video = record["video_id"]
    previous = record["previous_frame_index"]
    current = record["current_frame_index"]

    require(
        isinstance(model, str) and bool(model.strip()),
        "Invalid model name.",
    )

    require(
        is_integer(video) and 1 <= video <= 1000,
        "Invalid video ID.",
    )

    require(
        is_integer(previous)
        and is_integer(current)
        and previous >= 1
        and current == previous + 1,
        "Transition frames must be consecutive.",
    )

    expected_id = (
        f"{video:04d}_{previous:06d}_{current:06d}"
    )

    require(
        record["transition_id"] == expected_id,
        "Incorrect transition ID.",
    )

    for key in (
        "previous_timestamp_seconds",
        "current_timestamp_seconds",
    ):
        value = record[key]

        if not is_missing(value):
            require(
                finite_number(value) and value >= 0,
                "Invalid timestamp.",
            )

    t0 = record["previous_timestamp_seconds"]
    t1 = record["current_timestamp_seconds"]

    if not is_missing(t0) and not is_missing(t1):
        require(t1 >= t0, "Decreasing timestamps.")

    cut = record["is_scene_cut"]
    has_flow = record["has_flow"]

    require(is_boolean(cut), "Invalid scene-cut flag.")
    require(is_boolean(has_flow), "Invalid flow flag.")

    require(
        record["flow_direction"] == "current_to_previous",
        "Incorrect flow direction.",
    )

    status = record["temporal_status"]
    reason = record["temporal_exclusion_reason"]

    require(
        status in ("valid", "skipped"),
        "Invalid temporal status.",
    )

    require(
        is_integer(record["total_pixels"])
        and record["total_pixels"] == TOTAL_PIXELS,
        "Incorrect total pixel count.",
    )

    bounds = record["in_bounds_pixels"]
    valid = record["valid_pixels"]
    fraction = record["valid_pixel_fraction"]

    mask_unavailable = bool(cut) or not bool(has_flow)

    if mask_unavailable:
        require(
            all(
                is_missing(value)
                for value in (bounds, valid, fraction)
            ),
            "Excluded transition must not have mask counts.",
        )

    else:
        # CSV files may represent integer counts as floats
        # when a column also contains missing values.
        for value in (bounds, valid):
            require(
                finite_number(value)
                and float(value).is_integer()
                and 0 <= value <= TOTAL_PIXELS,
                "Invalid mask pixel count.",
            )

        require(
            valid <= bounds,
            "Valid pixels exceed in-bounds pixels.",
        )

        require(
            finite_number(fraction)
            and math.isclose(
                float(fraction),
                float(valid) / TOTAL_PIXELS,
                abs_tol=1e-12,
                rel_tol=1e-9,
            ),
            "Incorrect valid pixel fraction.",
        )

    if status == "valid":
        require(
            is_missing(reason),
            "Valid transition has an exclusion reason.",
        )

        require(
            not mask_unavailable and valid > 0,
            "Valid transition lacks usable pixels.",
        )

        for metric in TEMPORAL_ERROR_NAMES:
            value = record[metric]

            require(
                finite_number(value) and value >= 0,
                f"Invalid {metric}.",
            )

        require(
            record["raw_mc_error"] <= 1.0 + 1e-6,
            "Raw MC error exceeds its expected range.",
        )

    else:
        require(
            reason in EXCLUSION_REASONS,
            "Unknown temporal exclusion reason.",
        )

        for metric in TEMPORAL_ERROR_NAMES:
            require(
                is_missing(record[metric]),
                "Skipped transition contains a metric value.",
            )

        if cut:
            require(reason == "scene_cut", "Incorrect cut reason.")

        elif not has_flow:
            require(
                reason == "missing_flow",
                "Incorrect missing-flow reason.",
            )

        elif bounds == 0:
            require(
                reason == "no_in_bounds_pixels",
                "Incorrect bounds exclusion.",
            )

        elif valid == 0:
            require(
                reason == "no_photometrically_valid_pixels",
                "Incorrect photometric exclusion.",
            )

        else:
            require(
                reason == "insufficient_valid_pixels",
                "Incorrect valid-pixel exclusion.",
            )

    for metric in TCC_METRIC_NAMES:
        value = record[metric]
        metric_status = record[f"{metric}_status"]
        metric_reason = record[f"{metric}_exclusion_reason"]

        require(
            metric_status in ("valid", "skipped", "disabled"),
            f"Invalid {metric} status.",
        )

        if metric_status == "valid":
            require(
                status == "valid"
                and valid >= 2
                and finite_number(value)
                and -1 <= value <= 1
                and is_missing(metric_reason),
                f"Invalid {metric} value or support.",
            )

        elif metric_status == "disabled":
            require(
                is_missing(value)
                and is_missing(metric_reason),
                f"Disabled {metric} contains data.",
            )

        else:
            allowed = (
                "constant_map",
                "insufficient_correlation_pixels",
            )

            if metric == "gt_tcc":
                allowed += ("missing_ground_truth",)

            require(
                is_missing(value),
                f"Skipped {metric} contains a value.",
            )

            if status == "skipped":
                require(
                    metric_reason == reason,
                    f"Incorrect {metric} transition exclusion.",
                )
            else:
                require(
                    metric_reason in allowed,
                    f"Unknown {metric} exclusion reason.",
                )

    return record


def validate_transition_records(records):
    """Return a validated copy in canonical column order."""

    if isinstance(records, pd.DataFrame):
        df = records.copy(deep=True)

    elif isinstance(records, (list, tuple)):
        require(bool(records), "No transition records.")

        for record in records:
            require(
                isinstance(record, dict)
                and set(record) == set(TRANSITION_RECORD_COLUMNS),
                "Invalid transition record schema.",
            )

        df = pd.DataFrame(records)

    else:
        raise TypeError(
            "Records must be a DataFrame, list or tuple."
        )

    require(not df.empty, "No transition records.")
    require(df.columns.is_unique, "Duplicate columns.")

    require(
        set(df.columns) == set(TRANSITION_RECORD_COLUMNS),
        "Unexpected transition table schema.",
    )

    df = df.loc[:, list(TRANSITION_RECORD_COLUMNS)]

    for record in df.to_dict(orient="records"):
        validate_transition_record(record)

    require(
        not df.duplicated(
            subset=list(IDENTITY_COLUMNS)
        ).any(),
        "Duplicate transition identity.",
    )

    return df.reset_index(drop=True)


def summarize_values(values):
    values = np.asarray(values, dtype=np.float64)

    require(
        values.ndim == 1 and np.isfinite(values).all(),
        "Statistics require finite one-dimensional values.",
    )

    if len(values) == 0:
        return dict.fromkeys(STAT_COLUMNS, float("nan"))

    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def metric_status_column(metric):
    if metric in TCC_METRIC_NAMES:
        return f"{metric}_status"
    return "temporal_status"


def summarize_counts(group, metric="raw_mc_error"):
    total = len(group)

    valid = int(
        group[metric_status_column(metric)].eq("valid").sum()
    )

    return {
        "total_transitions": total,
        "valid_count": valid,
        "skipped_count": total - valid,
        "valid_fraction": valid / total,
    }


def valid_values(group, metric):
    return group.loc[
        group[metric_status_column(metric)].eq("valid"),
        metric,
    ].to_numpy(dtype=np.float64)


def _per_video(df, metric_names):
    rows = []

    for (model, video), group in df.groupby(
        ["model_name", "video_id"],
        sort=True,
    ):
        for metric in metric_names:
            counts = summarize_counts(group, metric)
            row = {
                "model_name": model,
                "video_id": int(video),
                "metric": metric,
            }

            row.update(counts)
            row.update(
                summarize_values(valid_values(group, metric))
            )

            rows.append(row)

    return pd.DataFrame(rows, columns=PER_VIDEO_COLUMNS)


def aggregate_temporal_per_video(
    records,
    metric_names=TEMPORAL_ERROR_NAMES,
):
    names = validate_metric_names(metric_names)
    df = validate_transition_records(records)

    return _per_video(df, names)


def aggregate_temporal_summary(
    records,
    metric_names=TEMPORAL_ERROR_NAMES,
):
    """Report transition-weighted and video-weighted statistics."""

    names = validate_metric_names(metric_names)
    df = validate_transition_records(records)
    per_video = _per_video(df, names)

    rows = []

    for model, group in df.groupby("model_name", sort=True):
        total_videos = int(group["video_id"].nunique())

        for metric in names:
            counts = summarize_counts(group, metric)

            valid_videos = int(
                group.loc[
                    group[metric_status_column(metric)].eq("valid"),
                    "video_id",
                ].nunique()
            )
            video_means = per_video.loc[
                per_video["model_name"].eq(model)
                & per_video["metric"].eq(metric)
                & per_video["valid_count"].gt(0),
                "mean",
            ].to_numpy(dtype=np.float64)

            for weighting, values in (
                (
                    "transition_weighted",
                    valid_values(group, metric),
                ),
                ("video_weighted", video_means),
            ):
                row = {
                    "model_name": model,
                    "metric": metric,
                    "aggregation": weighting,
                    "total_videos": total_videos,
                    "valid_videos": valid_videos,
                }

                row.update(counts)
                row.update(summarize_values(values))

                rows.append(row)

    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def aggregate_temporal_exclusions(records):
    """Summarize observed exclusion reasons by model."""

    df = validate_transition_records(records)
    rows = []

    for model, group in df.groupby("model_name", sort=True):
        skipped = group.loc[
            group["temporal_status"].eq("skipped")
        ]

        for reason, excluded in skipped.groupby(
            "temporal_exclusion_reason",
            sort=True,
        ):
            rows.append({
                "model_name": model,
                "exclusion_reason": reason,
                "excluded_count": len(excluded),
                "affected_videos": int(
                    excluded["video_id"].nunique()
                ),
                "fraction_of_transitions": (
                    len(excluded) / len(group)
                ),
                "fraction_of_skipped": (
                    len(excluded) / len(skipped)
                ),
            })

        for metric in TCC_METRIC_NAMES:
            metric_skipped = group.loc[
                group[f"{metric}_status"].eq("skipped")
            ]

            for reason, excluded in metric_skipped.groupby(
                f"{metric}_exclusion_reason",
                sort=True,
            ):
                rows.append({
                    "model_name": model,
                    "exclusion_reason": f"{metric}:{reason}",
                    "excluded_count": len(excluded),
                    "affected_videos": int(
                        excluded["video_id"].nunique()
                    ),
                    "fraction_of_transitions": (
                        len(excluded) / len(group)
                    ),
                    "fraction_of_skipped": (
                        len(excluded) / len(metric_skipped)
                    ),
                })

    return pd.DataFrame(rows, columns=EXCLUSION_COLUMNS)
