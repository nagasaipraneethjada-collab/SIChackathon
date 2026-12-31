"""
Common frame-level fixation evaluation.

Reuses the verified SALICON metric formulas
while supporting variable annotation resolutions
and independent metric availability.
"""

import math

import numpy as np
import torch

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample
)

from evaluation.fixation_metrics import (
    nss_metric,
    auc_judd_metric,
    resize_prediction
)


FIXATION_METRIC_NAMES = (
    "nss",
    "fixation_auc"
)


FIXATION_QUALITY_STATUSES = (
    "missing",
    "empty",
    "all_positive",
    "valid"
)


def validate_fixation_metric_names(metric_names):
    """Validate requested frame-level fixation metrics."""

    if not isinstance(metric_names, (list, tuple)):
        raise ValueError(
            "Fixation metric names must be a list or tuple."
        )

    if not metric_names:
        raise ValueError(
            "At least one fixation metric is required."
        )

    for name in metric_names:

        if (
            not isinstance(name, str)
            or name not in FIXATION_METRIC_NAMES
        ):
            raise ValueError(
                f"Unsupported fixation metric: {name}"
            )

    if len(set(metric_names)) != len(metric_names):
        raise ValueError(
            "Duplicate fixation metric names."
        )

    return tuple(metric_names)


def classify_fixation_map(fixation_map):
    """Classify a binary fixation annotation."""

    if fixation_map is None:
        return "missing"

    if not isinstance(fixation_map, np.ndarray):
        raise ValueError(
            "Expected a NumPy fixation map."
        )

    if fixation_map.ndim != 2 or fixation_map.size == 0:
        raise ValueError(
            "Expected a nonempty 2D fixation map."
        )

    if not np.isin(fixation_map, [0, 1]).all():
        raise ValueError(
            "Fixation map must be binary."
        )

    if not fixation_map.any():
        return "empty"

    if fixation_map.all():
        return "all_positive"

    return "valid"


@torch.no_grad()
def prepare_fixation_prediction(frame, prediction):
    """
    Validate and resize a prediction to the
    original annotation resolution.

    Returns a two-dimensional NumPy array.
    """

    if not isinstance(frame, FrameSample):
        raise ValueError(
            "Expected a FrameSample."
        )

    if not isinstance(prediction, PredictionSample):
        raise ValueError(
            "Expected a PredictionSample."
        )

    frame.validate()
    prediction.validate_against(frame)

    tensor = (
        prediction.prediction
        .detach()
        .to(device="cpu", dtype=torch.float32)
        .unsqueeze(0)
    )

    resized = resize_prediction(
        tensor,
        output_size=frame.original_size
    )

    result = resized[0, 0].numpy()

    if result.shape != frame.original_size:
        raise ValueError(
            "Resized prediction shape mismatch."
        )

    if not np.isfinite(result).all():
        raise ValueError(
            "Resized prediction contains nonfinite values."
        )

    return result


@torch.no_grad()
def evaluate_fixation_frame(
    frame,
    prediction,
    metric_names=FIXATION_METRIC_NAMES
):
    """
    Evaluate requested fixation metrics.

    Unavailable metrics return None with an
    explicit status and exclusion reason.

    Invalid contracts raise ValueError.
    """

    metric_names = validate_fixation_metric_names(
        metric_names
    )

    if not isinstance(frame, FrameSample):
        raise ValueError(
            "Expected a FrameSample."
        )

    if not isinstance(prediction, PredictionSample):
        raise ValueError(
            "Expected a PredictionSample."
        )

    frame.validate()
    prediction.validate_against(frame)

    quality = classify_fixation_map(
        frame.fixation_map
    )

    result = {
        "fixation_quality": quality,
        "nss": None,
        "nss_status": "not_requested",
        "nss_exclusion_reason": None,
        "fixation_auc": None,
        "fixation_auc_status": "not_requested",
        "fixation_auc_exclusion_reason": None
    }

    if quality in ("missing", "empty"):

        reason = (
            "missing_fixation_annotation"
            if quality == "missing"
            else "empty_fixation_map"
        )

        for name in metric_names:

            result[f"{name}_status"] = "skipped"

            result[f"{name}_exclusion_reason"] = reason

        return result

    eligible = []

    for name in metric_names:

        if (
            name == "fixation_auc"
            and quality == "all_positive"
        ):

            result[f"{name}_status"] = "skipped"

            result[f"{name}_exclusion_reason"] = (
                "no_nonfixation_pixels"
            )

        else:

            eligible.append(name)

    if not eligible:
        return result

    resized = prepare_fixation_prediction(
        frame, prediction
    )

    functions = {
        "nss": nss_metric,
        "fixation_auc": auc_judd_metric
    }

    for name in eligible:

        value = float(
            functions[name](
                resized,
                frame.fixation_map
            )
        )

        if not math.isfinite(value):
            raise ValueError(
                f"Nonfinite {name} for frame "
                f"{frame.frame_id}."
            )

        if (
            name == "fixation_auc"
            and not 0.0 <= value <= 1.0
        ):
            raise ValueError(
                "Fixation ROC-AUC outside valid range."
            )

        result[name] = value
        result[f"{name}_status"] = "valid"

    return result
