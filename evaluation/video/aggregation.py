"""Validation and aggregation of video saliency evaluation records."""

import numbers

import numpy as np
import pandas as pd

from evaluation.video.records import (
    UNIFIED_FRAME_RECORD_COLUMNS,
)


SPATIAL_METRICS = (
    "cc", "sim", "kl", "mse"
)

FIXATION_METRICS = (
    "nss", "fixation_auc", "sauc"
)

FRAME_METRICS = SPATIAL_METRICS + FIXATION_METRICS

IDENTITY_COLUMNS = (
    "model_name",
    "video_id",
    "frame_index",
)

METRIC_STATUS_COLUMNS = {
    metric: (
        "spatial_status"
        if metric in SPATIAL_METRICS
        else f"{metric}_status"
    )
    for metric in FRAME_METRICS
}

METRIC_REASON_COLUMNS = {
    metric: (
        "spatial_exclusion_reason"
        if metric in SPATIAL_METRICS
        else f"{metric}_exclusion_reason"
    )
    for metric in FRAME_METRICS
}

METRIC_BOUNDS = {
    "cc": (-1.0, 1.0),
    "sim": (0.0, 1.0),
    "kl": (0.0, None),
    "mse": (0.0, 1.0),
    "nss": (None, None),
    "fixation_auc": (0.0, 1.0),
    "sauc": (0.0, 1.0),
}

BOUND_TOLERANCE = 1e-6


def validate_metric_names(metric_names):
    """Validate an explicit, nonempty metric selection."""

    if not isinstance(metric_names, (list, tuple)):
        raise TypeError(
            "metric_names must be a list or tuple"
        )

    if not metric_names:
        raise ValueError(
            "At least one metric must be requested"
        )

    for metric in metric_names:

        if not isinstance(metric, str):
            raise TypeError(
                "Metric names must be strings"
            )

        if metric not in FRAME_METRICS:
            raise ValueError(
                f"Unsupported metric: {metric}"
            )

    if len(metric_names) != len(set(metric_names)):
        raise ValueError(
            "Duplicate metric names are not allowed"
        )

    return tuple(metric_names)


def _is_missing(value):
    """Recognize scalar missing values."""

    if not pd.api.types.is_scalar(value):
        raise TypeError(
            "Record values must be scalar"
        )

    return bool(pd.isna(value))


def _validate_numeric_metric(value, metric):
    """Validate finite numeric values and metric bounds."""

    if isinstance(value, (bool, np.bool_)):
        raise TypeError(
            f"{metric} cannot be boolean"
        )

    if not isinstance(value, numbers.Real):
        raise TypeError(
            f"{metric} must be numeric"
        )

    value = float(value)

    if not np.isfinite(value):
        raise ValueError(
            f"{metric} must be finite"
        )

    lower, upper = METRIC_BOUNDS[metric]

    if lower is not None:
        if value < lower - BOUND_TOLERANCE:
            raise ValueError(
                f"{metric} below valid range: {value}"
            )

    if upper is not None:
        if value > upper + BOUND_TOLERANCE:
            raise ValueError(
                f"{metric} above valid range: {value}"
            )

    return value


def classify_metric_status(
    record,
    metric,
    requested_metrics,
):
    """Return valid, skipped, or not_requested."""

    requested = validate_metric_names(
        requested_metrics
    )

    if metric not in FRAME_METRICS:
        raise ValueError(
            f"Unsupported metric: {metric}"
        )

    value = record[metric]

    status = record[
        METRIC_STATUS_COLUMNS[metric]
    ]

    reason = record[
        METRIC_REASON_COLUMNS[metric]
    ]

    missing = _is_missing(value)

    reason_missing = _is_missing(reason)

    if metric in SPATIAL_METRICS:
        allowed = ("valid", "skipped")
    else:
        allowed = (
            "valid",
            "skipped",
            "not_requested",
        )

    if not isinstance(status, str):
        raise ValueError(
            f"Invalid status for {metric}: {status}"
        )

    if status not in allowed:
        raise ValueError(
            f"Invalid status for {metric}: {status}"
        )

    if not missing:
        _validate_numeric_metric(value, metric)

    if status == "skipped":

        if not missing:
            raise ValueError(
                f"Skipped metric has a value: {metric}"
            )

        if reason_missing:
            raise ValueError(
                f"Missing exclusion reason: {metric}"
            )

        if not isinstance(reason, str):
            raise ValueError(
                f"Invalid exclusion reason: {metric}"
            )

        if not reason.strip():
            raise ValueError(
                f"Empty exclusion reason: {metric}"
            )

    elif not reason_missing:

        raise ValueError(
            f"Unexpected exclusion reason: {metric}"
        )

    if metric not in requested:

        if not missing:
            raise ValueError(
                f"Unrequested metric has a value: {metric}"
            )

        if metric in FIXATION_METRICS:
            if status != "not_requested":
                raise ValueError(
                    f"Unexpected fixation status: {metric}"
                )

        return "not_requested"

    if status == "not_requested":
        raise ValueError(
            f"Requested metric marked not_requested: {metric}"
        )

    if status == "skipped":
        return "skipped"

    if missing:
        raise ValueError(
            f"Valid metric has no value: {metric}"
        )

    return "valid"


def _validate_identity(record):
    """Validate a unique frame identity."""

    name = record["model_name"]

    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            "model_name must be a nonempty string"
        )

    video_id = record["video_id"]
    frame_index = record["frame_index"]

    for label, value in (
        ("video_id", video_id),
        ("frame_index", frame_index),
    ):

        if isinstance(value, (bool, np.bool_)):
            raise TypeError(
                f"{label} cannot be boolean"
            )

        if not isinstance(value, numbers.Integral):
            raise TypeError(
                f"{label} must be an integer"
            )

    if not 1 <= video_id <= 1000:
        raise ValueError(
            f"Invalid video_id: {video_id}"
        )

    if frame_index < 1:
        raise ValueError(
            f"Invalid frame_index: {frame_index}"
        )

    expected = (
        f"{video_id:04d}_{frame_index:06d}"
    )

    actual = record["frame_id"]

    if not isinstance(actual, str):
        raise ValueError(
            "frame_id must be a string"
        )

    if actual != expected:
        raise ValueError(
            f"Invalid frame_id: {actual}; "
            f"expected {expected}"
        )


def validate_frame_records(
    records,
    requested_metrics,
):
    """Validate unified records and return a defensive copy."""

    requested = validate_metric_names(
        requested_metrics
    )

    if isinstance(records, pd.DataFrame):

        df = records.copy(deep=True)

    elif isinstance(records, (list, tuple)):

        if not records:
            raise ValueError(
                "Frame records cannot be empty"
            )

        if not all(
            isinstance(record, dict)
            for record in records
        ):
            raise TypeError(
                "Each frame record must be a dictionary"
            )

        for record in records:

            if set(record) != set(
                UNIFIED_FRAME_RECORD_COLUMNS
            ):
                raise ValueError(
                    "Invalid unified record schema"
                )

        df = pd.DataFrame.from_records(records)

    else:

        raise TypeError(
            "records must be a DataFrame, list, or tuple"
        )

    if df.empty:
        raise ValueError(
            "Frame records cannot be empty"
        )

    if not df.columns.is_unique:
        raise ValueError(
            "Duplicate DataFrame columns"
        )

    expected = set(UNIFIED_FRAME_RECORD_COLUMNS)
    actual = set(df.columns)

    if actual != expected:

        raise ValueError(
            "Invalid unified record schema; "
            f"missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )

    df = df.loc[
        :, list(UNIFIED_FRAME_RECORD_COLUMNS)
    ].copy()

    for record in df.to_dict(orient="records"):

        _validate_identity(record)

        for metric in FRAME_METRICS:

            classify_metric_status(
                record,
                metric,
                requested,
            )

    if df.duplicated(
        subset=list(IDENTITY_COLUMNS)
    ).any():

        raise ValueError(
            "Duplicate model/video/frame identities"
        )

    return df.reset_index(drop=True)


def get_metric_values(
    records,
    metric,
    requested_metrics,
):
    """Return valid metric observations as float64 values."""

    requested = validate_metric_names(
        requested_metrics
    )

    if metric not in requested:
        raise ValueError(
            f"Metric was not requested: {metric}"
        )

    df = validate_frame_records(
        records,
        requested,
    )

    values = []

    for record in df.to_dict(orient="records"):

        status = classify_metric_status(
            record,
            metric,
            requested,
        )

        if status == "valid":
            values.append(float(record[metric]))

    return np.asarray(
        values,
        dtype=np.float64,
    )


# Per-video aggregation.

PER_VIDEO_COLUMNS = (
    "model_name",
    "video_id",
    "metric",
    "total_frames",
    "valid_count",
    "skipped_count",
    "not_requested_count",
    "missing_count",
    "valid_fraction",
    "mean",
    "std",
    "min",
    "max",
)


def summarize_values(values):
    """Summarize finite observations using population std."""

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    if values.ndim != 1:
        raise ValueError(
            "Metric observations must be one-dimensional"
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Metric observations must be finite"
        )

    if values.size == 0:

        return {
            "mean": np.nan,
            "std": np.nan,
            "min": np.nan,
            "max": np.nan,
        }

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=0)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _summarize_metric_group(
    group,
    metric,
    requested_metrics,
):
    """Summarize a previously validated record group."""

    total = len(group)

    if metric not in requested_metrics:

        valid_count = 0
        skipped_count = 0
        not_requested_count = total

        values = np.empty(
            0,
            dtype=np.float64,
        )

    else:

        status_column = METRIC_STATUS_COLUMNS[
            metric
        ]

        statuses = group[status_column]

        valid_mask = statuses.eq("valid")

        valid_count = int(valid_mask.sum())

        skipped_count = int(
            statuses.eq("skipped").sum()
        )

        not_requested_count = int(
            statuses.eq("not_requested").sum()
        )

        values = group.loc[
            valid_mask,
            metric,
        ].to_numpy(dtype=np.float64)

    if (
        valid_count
        + skipped_count
        + not_requested_count
        != total
    ):
        raise RuntimeError(
            "Metric coverage counts are inconsistent"
        )

    requested_count = (
        total - not_requested_count
    )

    valid_fraction = (
        valid_count / requested_count
        if requested_count > 0
        else np.nan
    )

    result = {
        "total_frames": total,
        "valid_count": valid_count,
        "skipped_count": skipped_count,
        "not_requested_count": not_requested_count,
        "missing_count": skipped_count,
        "valid_fraction": valid_fraction,
    }

    result.update(
        summarize_values(values)
    )

    return result


def aggregate_per_video(
    records,
    requested_metrics,
    include_unrequested=False,
):
    """Aggregate frame records by model, video and metric."""

    if type(include_unrequested) is not bool:
        raise TypeError(
            "include_unrequested must be boolean"
        )

    requested = validate_metric_names(
        requested_metrics
    )

    df = validate_frame_records(
        records,
        requested,
    )

    metrics = (
        FRAME_METRICS
        if include_unrequested
        else requested
    )

    rows = []

    grouped = df.groupby(
        ["model_name", "video_id"],
        sort=True,
    )

    for (model_name, video_id), group in grouped:

        for metric in metrics:

            row = {
                "model_name": model_name,
                "video_id": int(video_id),
                "metric": metric,
            }

            row.update(
                _summarize_metric_group(
                    group,
                    metric,
                    requested,
                )
            )

            rows.append(row)

    return pd.DataFrame.from_records(
        rows,
        columns=PER_VIDEO_COLUMNS,
    )


# Frame-weighted model aggregation.

MODEL_SUMMARY_COLUMNS = (
    "model_name",
    "metric",
    "aggregation",
    "total_videos",
    "valid_videos",
    "total_frames",
    "valid_count",
    "skipped_count",
    "not_requested_count",
    "missing_count",
    "valid_fraction",
    "mean",
    "std",
    "min",
    "max",
)


def aggregate_frame_weighted(
    records,
    requested_metrics,
    include_unrequested=False,
):
    """Aggregate model metrics with equal valid-frame weights."""

    if type(include_unrequested) is not bool:
        raise TypeError(
            "include_unrequested must be boolean"
        )

    requested = validate_metric_names(
        requested_metrics
    )

    df = validate_frame_records(
        records,
        requested,
    )

    metrics = (
        FRAME_METRICS
        if include_unrequested
        else requested
    )

    rows = []

    grouped = df.groupby(
        "model_name",
        sort=True,
    )

    for model_name, group in grouped:

        total_videos = int(
            group["video_id"].nunique()
        )

        for metric in metrics:

            if metric in requested:

                status_column = (
                    METRIC_STATUS_COLUMNS[metric]
                )

                valid_mask = group[
                    status_column
                ].eq("valid")

                valid_videos = int(
                    group.loc[
                        valid_mask,
                        "video_id",
                    ].nunique()
                )

            else:

                valid_videos = 0

            row = {
                "model_name": model_name,
                "metric": metric,
                "aggregation": "frame_weighted",
                "total_videos": total_videos,
                "valid_videos": valid_videos,
            }

            row.update(
                _summarize_metric_group(
                    group,
                    metric,
                    requested,
                )
            )

            rows.append(row)

    return pd.DataFrame.from_records(
        rows,
        columns=MODEL_SUMMARY_COLUMNS,
    )


# Video-weighted model aggregation.


def aggregate_video_weighted(
    records,
    requested_metrics,
    include_unrequested=False,
):
    """Aggregate model metrics with equal eligible-video weights.

    Mean, std, min and max describe eligible video means.
    Frame coverage counts describe the supplied frame records.
    """

    if type(include_unrequested) is not bool:
        raise TypeError(
            "include_unrequested must be boolean"
        )

    requested = validate_metric_names(
        requested_metrics
    )

    metrics = (
        FRAME_METRICS
        if include_unrequested
        else requested
    )

    per_video = aggregate_per_video(
        records,
        requested_metrics=requested,
        include_unrequested=include_unrequested,
    )

    rows = []

    grouped = per_video.groupby(
        "model_name",
        sort=True,
    )

    for model_name, model_group in grouped:

        for metric in metrics:

            group = model_group.loc[
                model_group["metric"].eq(metric)
            ]

            total_videos = int(
                group["video_id"].nunique()
            )

            eligible = group.loc[
                group["valid_count"].gt(0)
            ]

            valid_videos = len(eligible)

            total_frames = int(
                group["total_frames"].sum()
            )

            valid_count = int(
                group["valid_count"].sum()
            )

            skipped_count = int(
                group["skipped_count"].sum()
            )

            not_requested_count = int(
                group["not_requested_count"].sum()
            )

            missing_count = int(
                group["missing_count"].sum()
            )

            if (
                valid_count
                + skipped_count
                + not_requested_count
                != total_frames
            ):
                raise RuntimeError(
                    "Metric coverage counts are inconsistent"
                )

            if missing_count != skipped_count:
                raise RuntimeError(
                    "Missing measurement counts are inconsistent"
                )

            requested_count = (
                total_frames - not_requested_count
            )

            valid_fraction = (
                valid_count / requested_count
                if requested_count > 0
                else np.nan
            )

            video_means = eligible[
                "mean"
            ].to_numpy(dtype=np.float64)

            row = {
                "model_name": model_name,
                "metric": metric,
                "aggregation": "video_weighted",
                "total_videos": total_videos,
                "valid_videos": valid_videos,
                "total_frames": total_frames,
                "valid_count": valid_count,
                "skipped_count": skipped_count,
                "not_requested_count": not_requested_count,
                "missing_count": missing_count,
                "valid_fraction": valid_fraction,
            }

            row.update(
                summarize_values(video_means)
            )

            rows.append(row)

    return pd.DataFrame.from_records(
        rows,
        columns=MODEL_SUMMARY_COLUMNS,
    )


# Model-level coverage statistics.

COVERAGE_COLUMNS = (
    "model_name",
    "metric",
    "total_frames",
    "requested_frames",
    "valid_frames",
    "skipped_frames",
    "not_requested_frames",
    "missing_frames",
    "frame_coverage",
    "total_videos",
    "requested_videos",
    "valid_videos",
    "fully_valid_videos",
    "partially_valid_videos",
    "unavailable_videos",
    "video_coverage",
)


def aggregate_coverage(
    records,
    requested_metrics,
    include_unrequested=False,
):
    """Report frame and video coverage for supplied records.

    Coverage denominators exclude unrequested measurements.
    Videos absent from the input cannot be counted.
    """

    if type(include_unrequested) is not bool:
        raise TypeError(
            "include_unrequested must be boolean"
        )

    requested = validate_metric_names(
        requested_metrics
    )

    per_video = aggregate_per_video(
        records,
        requested_metrics=requested,
        include_unrequested=include_unrequested,
    )

    metrics = (
        FRAME_METRICS
        if include_unrequested
        else requested
    )

    rows = []

    for model_name, model_group in per_video.groupby(
        "model_name",
        sort=True,
    ):

        for metric in metrics:

            group = model_group.loc[
                model_group["metric"].eq(metric)
            ]

            total_frames = int(
                group["total_frames"].sum()
            )

            valid_frames = int(
                group["valid_count"].sum()
            )

            skipped_frames = int(
                group["skipped_count"].sum()
            )

            not_requested_frames = int(
                group["not_requested_count"].sum()
            )

            missing_frames = int(
                group["missing_count"].sum()
            )

            requested_frames = (
                total_frames - not_requested_frames
            )

            requested_per_video = (
                group["total_frames"]
                - group["not_requested_count"]
            )

            requested_mask = (
                requested_per_video.gt(0)
            )

            valid_mask = group[
                "valid_count"
            ].gt(0)

            fully_valid_mask = (
                requested_mask
                & group["valid_count"].eq(
                    requested_per_video
                )
            )

            partially_valid_mask = (
                requested_mask
                & valid_mask
                & ~fully_valid_mask
            )

            unavailable_mask = (
                requested_mask
                & ~valid_mask
            )

            total_videos = int(
                group["video_id"].nunique()
            )

            requested_videos = int(
                requested_mask.sum()
            )

            valid_videos = int(
                valid_mask.sum()
            )

            fully_valid_videos = int(
                fully_valid_mask.sum()
            )

            partially_valid_videos = int(
                partially_valid_mask.sum()
            )

            unavailable_videos = int(
                unavailable_mask.sum()
            )

            if (
                valid_frames + skipped_frames
                != requested_frames
            ):
                raise RuntimeError(
                    "Requested frame counts are inconsistent"
                )

            if missing_frames != skipped_frames:
                raise RuntimeError(
                    "Missing frame counts are inconsistent"
                )

            if (
                fully_valid_videos
                + partially_valid_videos
                != valid_videos
            ):
                raise RuntimeError(
                    "Valid video counts are inconsistent"
                )

            if (
                valid_videos + unavailable_videos
                != requested_videos
            ):
                raise RuntimeError(
                    "Requested video counts are inconsistent"
                )

            frame_coverage = (
                valid_frames / requested_frames
                if requested_frames > 0
                else np.nan
            )

            video_coverage = (
                valid_videos / requested_videos
                if requested_videos > 0
                else np.nan
            )

            rows.append({
                "model_name": model_name,
                "metric": metric,
                "total_frames": total_frames,
                "requested_frames": requested_frames,
                "valid_frames": valid_frames,
                "skipped_frames": skipped_frames,
                "not_requested_frames": not_requested_frames,
                "missing_frames": missing_frames,
                "frame_coverage": frame_coverage,
                "total_videos": total_videos,
                "requested_videos": requested_videos,
                "valid_videos": valid_videos,
                "fully_valid_videos": fully_valid_videos,
                "partially_valid_videos": partially_valid_videos,
                "unavailable_videos": unavailable_videos,
                "video_coverage": video_coverage,
            })

    return pd.DataFrame.from_records(
        rows,
        columns=COVERAGE_COLUMNS,
    )


# Exclusion-reason statistics.

EXCLUSION_COLUMNS = (
    "model_name",
    "metric",
    "exclusion_reason",
    "excluded_count",
    "affected_videos",
    "requested_frames",
    "skipped_frames",
    "fraction_of_requested",
    "fraction_of_skipped",
)


def aggregate_exclusion_reasons(
    records,
    requested_metrics,
):
    """Summarize observed exclusion reasons per model and metric.

    Only requested metrics and skipped measurements contribute.
    Models without exclusions produce no exclusion rows.
    """

    requested = validate_metric_names(
        requested_metrics
    )

    df = validate_frame_records(
        records,
        requested_metrics=requested,
    )

    rows = []

    for model_name, model_group in df.groupby(
        "model_name",
        sort=True,
    ):

        for metric in requested:

            status_column = METRIC_STATUS_COLUMNS[
                metric
            ]

            reason_column = METRIC_REASON_COLUMNS[
                metric
            ]

            statuses = model_group[
                status_column
            ]

            requested_frames = int(
                statuses.ne("not_requested").sum()
            )

            skipped = model_group.loc[
                statuses.eq("skipped")
            ]

            skipped_frames = len(skipped)

            if skipped_frames == 0:
                continue

            if requested_frames <= 0:
                raise RuntimeError(
                    "Skipped measurements require "
                    "requested measurements"
                )

            if skipped_frames > requested_frames:
                raise RuntimeError(
                    "Skipped count exceeds requested count"
                )

            counted_exclusions = 0

            for reason, reason_group in skipped.groupby(
                reason_column,
                sort=True,
                dropna=False,
            ):

                if (
                    not isinstance(reason, str)
                    or not reason.strip()
                ):
                    raise RuntimeError(
                        "Invalid exclusion reason"
                    )

                excluded_count = len(reason_group)

                affected_videos = int(
                    reason_group["video_id"].nunique()
                )

                counted_exclusions += excluded_count

                rows.append({
                    "model_name": model_name,
                    "metric": metric,
                    "exclusion_reason": reason,
                    "excluded_count": excluded_count,
                    "affected_videos": affected_videos,
                    "requested_frames": requested_frames,
                    "skipped_frames": skipped_frames,
                    "fraction_of_requested": (
                        excluded_count / requested_frames
                    ),
                    "fraction_of_skipped": (
                        excluded_count / skipped_frames
                    ),
                })

            if counted_exclusions != skipped_frames:
                raise RuntimeError(
                    "Exclusion reason counts do not "
                    "match skipped measurements"
                )

    result = pd.DataFrame.from_records(
        rows,
        columns=EXCLUSION_COLUMNS,
    )

    return result.astype({
        "model_name": "str",
        "metric": "str",
        "exclusion_reason": "str",
        "excluded_count": "int64",
        "affected_videos": "int64",
        "requested_frames": "int64",
        "skipped_frames": "int64",
        "fraction_of_requested": "float64",
        "fraction_of_skipped": "float64",
    })
