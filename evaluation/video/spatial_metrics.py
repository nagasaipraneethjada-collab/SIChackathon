"""
Common frame-level spatial saliency evaluation.

This module reuses the existing SALICON metric
implementations for consistent model comparisons.
"""

import math

import torch

from evaluation.saliency_metrics import (
    compute_saliency_metrics
)

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample
)


SPATIAL_METRIC_NAMES = (
    "cc",
    "sim",
    "kl",
    "mse"
)


def validate_metric_names(metric_names):
    """
    Validate the requested spatial metric names.
    """

    if not isinstance(metric_names, (list, tuple)):
        raise ValueError(
            "Metric names must be a list or tuple."
        )

    if not metric_names:
        raise ValueError(
            "At least one metric is required."
        )

    for name in metric_names:

        if not isinstance(name, str):
            raise ValueError(
                "Metric names must be strings."
            )

        if name not in SPATIAL_METRIC_NAMES:
            raise ValueError(
                f"Unsupported spatial metric: {name}"
            )

    if len(set(metric_names)) != len(metric_names):
        raise ValueError(
            "Duplicate metric names are not allowed."
        )

    return tuple(metric_names)


@torch.no_grad()
def evaluate_spatial_frame(
    frame,
    prediction,
    metric_names=SPATIAL_METRIC_NAMES
):
    """
    Evaluate spatial saliency for one video frame.

    Parameters
    ----------
    frame : FrameSample
        Source frame and ground-truth saliency.

    prediction : PredictionSample
        Model prediction aligned with the frame.

    metric_names : list or tuple
        Requested spatial evaluation metrics.

    Returns
    -------
    dict
        Metric names mapped to Python floats.

    Notes
    -----
    Metrics are computed on CPU in float32 at
    the common model resolution of 192 x 256.

    Missing ground truth raises ValueError.
    Missing-data handling will be implemented
    in the per-frame evaluation layer.
    """

    metric_names = validate_metric_names(
        metric_names
    )

    if not isinstance(frame, FrameSample):
        raise ValueError(
            "Expected a FrameSample."
        )

    if not isinstance(
        prediction, PredictionSample
    ):
        raise ValueError(
            "Expected a PredictionSample."
        )

    frame.validate()

    prediction.validate_against(frame)

    if not frame.has_saliency:
        raise ValueError(
            f"Missing saliency annotation "
            f"for frame {frame.frame_id}."
        )

    pred_tensor = (
        prediction.prediction
        .detach()
        .to(device="cpu", dtype=torch.float32)
        .unsqueeze(0)
    )

    target_tensor = (
        frame.saliency
        .detach()
        .to(device="cpu", dtype=torch.float32)
        .unsqueeze(0)
    )

    metrics = compute_saliency_metrics(
        pred_tensor,
        target_tensor,
        reduction="none"
    )

    results = {}

    for name in metric_names:

        value = float(
            metrics[name].item()
        )

        if not math.isfinite(value):
            raise ValueError(
                f"Nonfinite {name} metric "
                f"for frame {frame.frame_id}."
            )

        results[name] = value

    return results
