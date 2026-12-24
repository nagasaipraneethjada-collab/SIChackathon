"""
Standardized per-frame evaluation records.

Records contain metadata, spatial metrics,
annotation availability and map quality.
"""

import torch

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample
)

from evaluation.video.spatial_metrics import (
    SPATIAL_METRIC_NAMES,
    validate_metric_names,
    evaluate_spatial_frame
)

from evaluation.video.map_quality import (
    classify_saliency_map,
    get_spatial_exclusion_reason
)


FRAME_RECORD_COLUMNS = (
    "model_name",
    "video_id",
    "frame_index",
    "frame_id",
    "timestamp_seconds",
    "original_height",
    "original_width",
    "is_scene_cut",
    "has_saliency",
    "has_fixation_annotation",
    "fixation_count",
    "inference_ms",
    "saliency_quality",
    "prediction_quality",
    "spatial_status",
    "spatial_exclusion_reason",
    "cc",
    "sim",
    "kl",
    "mse"
)


@torch.no_grad()
def build_frame_record(
    frame,
    prediction,
    metric_names=SPATIAL_METRIC_NAMES
):
    """
    Build one standardized evaluation record.

    Missing and degenerate ground-truth maps
    are skipped with an explicit reason.

    Degenerate predictions remain eligible
    when ground truth is nonconstant.

    Invalid contracts raise ValueError.

    Unavailable or unrequested metrics use None.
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

    height, width = frame.original_size

    saliency_quality = classify_saliency_map(
        frame.saliency
    )

    prediction_quality = classify_saliency_map(
        prediction.prediction
    )

    exclusion_reason = (
        get_spatial_exclusion_reason(
            saliency_quality
        )
    )

    record = {
        "model_name": prediction.model_name,
        "video_id": frame.video_id,
        "frame_index": frame.frame_index,
        "frame_id": frame.frame_id,
        "timestamp_seconds":
            frame.timestamp_seconds,
        "original_height": height,
        "original_width": width,
        "is_scene_cut": frame.is_scene_cut,
        "has_saliency": frame.has_saliency,
        "has_fixation_annotation":
            frame.has_fixation_annotation,
        "fixation_count": frame.fixation_count,
        "inference_ms": prediction.inference_ms,
        "saliency_quality": saliency_quality,
        "prediction_quality": prediction_quality,
        "spatial_status": "pending",
        "spatial_exclusion_reason":
            exclusion_reason,
        "cc": None,
        "sim": None,
        "kl": None,
        "mse": None
    }

    if exclusion_reason is not None:

        record["spatial_status"] = "skipped"

        return record

    metrics = evaluate_spatial_frame(
        frame,
        prediction,
        metric_names=metric_names
    )

    record.update(metrics)

    record["spatial_status"] = "valid"

    return record


# Unified spatial and fixation evaluation.

from evaluation.video.fixation_metrics import (
    FIXATION_METRIC_NAMES,
    classify_fixation_map,
    evaluate_fixation_frame
)

from evaluation.video.fixation_pool import (
    VideoFixationPool
)

from evaluation.video.shuffled_auc import (
    evaluate_sauc_frame,
    validate_sauc_parameters
)


ALL_FIXATION_METRIC_NAMES = (
    "nss",
    "fixation_auc",
    "sauc"
)


FIXATION_RECORD_COLUMNS = (
    "fixation_quality",
    "nss",
    "nss_status",
    "nss_exclusion_reason",
    "fixation_auc",
    "fixation_auc_status",
    "fixation_auc_exclusion_reason",
    "sauc",
    "sauc_status",
    "sauc_exclusion_reason",
    "sauc_repetitions"
)


UNIFIED_FRAME_RECORD_COLUMNS = (
    tuple(FRAME_RECORD_COLUMNS)
    + FIXATION_RECORD_COLUMNS
)


def validate_unified_fixation_names(metric_names):
    """
    Validate optional fixation metric selection.

    An empty list or tuple disables fixation
    metric calculations.
    """

    if not isinstance(metric_names, (list, tuple)):
        raise ValueError(
            "Fixation metric names must be a list or tuple."
        )

    for name in metric_names:

        if (
            not isinstance(name, str)
            or name not in ALL_FIXATION_METRIC_NAMES
        ):
            raise ValueError(
                f"Unsupported fixation metric: {name}"
            )

    if len(set(metric_names)) != len(metric_names):
        raise ValueError(
            "Duplicate fixation metric names."
        )

    return tuple(metric_names)


@torch.no_grad()
def build_unified_frame_record(
    frame,
    prediction,
    spatial_metric_names=SPATIAL_METRIC_NAMES,
    fixation_metric_names=(),
    fixation_pool=None,
    sauc_repetitions=10,
    sauc_seed=42
):
    """
    Build a unified per-frame evaluation record.

    Preserves the existing spatial evaluation
    policy and adds independently available
    fixation metrics.

    Fixation evaluation is disabled by default.
    """

    fixation_metric_names = (
        validate_unified_fixation_names(
            fixation_metric_names
        )
    )

    if "sauc" in fixation_metric_names:

        validate_sauc_parameters(
            sauc_repetitions,
            sauc_seed
        )

        if not isinstance(
            fixation_pool, VideoFixationPool
        ):
            raise ValueError(
                "sAUC requires a VideoFixationPool."
            )

        if not fixation_pool.finalized:
            raise RuntimeError(
                "sAUC requires a finalized pool."
            )

    # Reuse existing spatial record construction.

    record = build_frame_record(
        frame,
        prediction,
        metric_names=spatial_metric_names
    )

    # Fixed schema, even when fixation evaluation
    # is disabled or annotations are unavailable.

    record.update({
        "fixation_quality": classify_fixation_map(
            frame.fixation_map
        ),
        "nss": None,
        "nss_status": "not_requested",
        "nss_exclusion_reason": None,
        "fixation_auc": None,
        "fixation_auc_status": "not_requested",
        "fixation_auc_exclusion_reason": None,
        "sauc": None,
        "sauc_status": "not_requested",
        "sauc_exclusion_reason": None,
        "sauc_repetitions": 0
    })

    standard_fixation_names = tuple(
        name
        for name in fixation_metric_names
        if name in FIXATION_METRIC_NAMES
    )

    if standard_fixation_names:

        fixation_result = evaluate_fixation_frame(
            frame,
            prediction,
            metric_names=standard_fixation_names
        )

        record.update(fixation_result)

    if "sauc" in fixation_metric_names:

        sauc_result = evaluate_sauc_frame(
            frame,
            prediction,
            fixation_pool,
            repetitions=sauc_repetitions,
            seed=sauc_seed
        )

        record.update(sauc_result)

    if tuple(record) != UNIFIED_FRAME_RECORD_COLUMNS:

        raise RuntimeError(
            "Unified frame record schema mismatch."
        )

    return record
