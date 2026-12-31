"""Structured records for temporal video saliency evaluation."""

import torch

from evaluation.video.temporal_metrics import (
    TEMPORAL_RESULT_FIELDS,
    DEFAULT_OCCLUSION_THRESHOLD,
    DEFAULT_NORMALIZATION_EPSILON,
    DEFAULT_MIN_VALID_PIXELS,
    evaluate_temporal_transition,
)


TRANSITION_METADATA_COLUMNS = (
    "model_name",
    "video_id",
    "previous_frame_index",
    "current_frame_index",
    "transition_id",
    "previous_timestamp_seconds",
    "current_timestamp_seconds",
    "is_scene_cut",
    "has_flow",
    "flow_direction",
)

TRANSITION_RECORD_COLUMNS = (
    TRANSITION_METADATA_COLUMNS
    + TEMPORAL_RESULT_FIELDS
)


@torch.no_grad()
def build_transition_record(
    transition,
    previous_frame,
    current_frame,
    occ_thr=DEFAULT_OCCLUSION_THRESHOLD,
    epsilon=DEFAULT_NORMALIZATION_EPSILON,
    min_valid_pixels=DEFAULT_MIN_VALID_PIXELS,
    compute_tcc=False,
):
    """Build one complete temporal evaluation record.

    Every consecutive-frame transition receives a record,
    including transitions excluded from metric aggregation.

    Missing metrics remain None rather than being replaced
    with zero.
    """

    metrics = evaluate_temporal_transition(
        transition,
        previous_frame,
        current_frame,
        occ_thr=occ_thr,
        epsilon=epsilon,
        min_valid_pixels=min_valid_pixels,
        compute_tcc=compute_tcc,
    )

    previous_timestamp = (
        previous_frame.timestamp_seconds
    )

    current_timestamp = (
        current_frame.timestamp_seconds
    )

    if (
        previous_timestamp is not None
        and current_timestamp is not None
        and current_timestamp < previous_timestamp
    ):
        raise ValueError(
            "Transition timestamps must be nondecreasing."
        )

    record = {
        "model_name": transition.model_name,
        "video_id": transition.video_id,
        "previous_frame_index": (
            transition.previous.frame_index
        ),
        "current_frame_index": (
            transition.current.frame_index
        ),
        "transition_id": transition.transition_id,
        "previous_timestamp_seconds": (
            None
            if previous_timestamp is None
            else float(previous_timestamp)
        ),
        "current_timestamp_seconds": (
            None
            if current_timestamp is None
            else float(current_timestamp)
        ),
        "is_scene_cut": transition.is_scene_cut,
        "has_flow": transition.has_flow,
        "flow_direction": transition.flow_direction,
    }

    record.update(metrics)

    if tuple(record) != TRANSITION_RECORD_COLUMNS:
        raise RuntimeError(
            "Unexpected transition record schema."
        )

    return record
