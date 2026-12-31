"""Common motion-compensated video saliency evaluation.

Motion utilities are reused from Person 2's temporal implementation,
commit 00a0731226231133fbdf745abf3d3ae68f36b6e1.

Unlike the original batch-level metric, unavailable transitions
are represented explicitly rather than assigned zero error.
"""

import math
import numbers

import torch
import torch.nn.functional as F

from motion.optical_flow import (
    warp,
    in_bounds_mask,
)

from evaluation.video.contracts import (
    FrameSample,
    TransitionSample,
    TEMPORAL_HEIGHT,
    TEMPORAL_WIDTH,
)


TEMPORAL_SIZE = (
    TEMPORAL_HEIGHT,
    TEMPORAL_WIDTH,
)

from evaluation.video.tcc import (
    evaluate_tcc_pair,
    TCC_METRIC_NAMES,
)


TEMPORAL_ERROR_NAMES = (
    "raw_mc_error",
    "normalized_mc_error",
)

TEMPORAL_METRIC_NAMES = (
    TEMPORAL_ERROR_NAMES + TCC_METRIC_NAMES
)


TCC_RESULT_FIELDS = (
    "tcc",
    "tcc_status",
    "tcc_exclusion_reason",
    "gt_tcc",
    "gt_tcc_status",
    "gt_tcc_exclusion_reason",
)


TEMPORAL_RESULT_FIELDS = (
    "raw_mc_error",
    "normalized_mc_error",
    "temporal_status",
    "temporal_exclusion_reason",
    "total_pixels",
    "in_bounds_pixels",
    "valid_pixels",
    "valid_pixel_fraction",
) + TCC_RESULT_FIELDS

DEFAULT_OCCLUSION_THRESHOLD = 0.1
DEFAULT_NORMALIZATION_EPSILON = 1e-6
DEFAULT_MIN_VALID_PIXELS = 1


def validate_temporal_parameters(
    occ_thr=DEFAULT_OCCLUSION_THRESHOLD,
    epsilon=DEFAULT_NORMALIZATION_EPSILON,
    min_valid_pixels=DEFAULT_MIN_VALID_PIXELS,
):
    """Validate common temporal evaluation parameters."""

    for name, value in (
        ("occ_thr", occ_thr),
        ("epsilon", epsilon),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not math.isfinite(float(value))
        ):
            raise ValueError(
                f"{name} must be a finite real number."
            )

    if not 0 < occ_thr <= 1:
        raise ValueError(
            "occ_thr must be in (0, 1]."
        )

    if not 0 < epsilon <= 1:
        raise ValueError(
            "epsilon must be in (0, 1]."
        )

    if type(min_valid_pixels) is not int:
        raise TypeError(
            "min_valid_pixels must be an integer."
        )

    total_pixels = (
        TEMPORAL_HEIGHT * TEMPORAL_WIDTH
    )

    if not 1 <= min_valid_pixels <= total_pixels:
        raise ValueError(
            "min_valid_pixels is outside the evaluation grid."
        )

    return (
        float(occ_thr),
        float(epsilon),
        min_valid_pixels,
    )


def validate_transition_frames(
    transition,
    previous_frame,
    current_frame,
):
    """Validate prediction and RGB frame correspondence."""

    if not isinstance(transition, TransitionSample):
        raise TypeError(
            "transition must be a TransitionSample."
        )

    if not isinstance(previous_frame, FrameSample):
        raise TypeError(
            "previous_frame must be a FrameSample."
        )

    if not isinstance(current_frame, FrameSample):
        raise TypeError(
            "current_frame must be a FrameSample."
        )

    transition.validate()
    previous_frame.validate()
    current_frame.validate()

    transition.previous.validate_against(
        previous_frame
    )

    transition.current.validate_against(
        current_frame
    )

    if (
        transition.is_scene_cut
        != current_frame.is_scene_cut
    ):
        raise ValueError(
            "Transition and current-frame scene-cut flags differ."
        )

    return transition


def resize_temporal_tensor(tensor):
    """Convert a CHW tensor to a CPU float32 BCHW tensor."""

    tensor = tensor.detach().to(
        device="cpu",
        dtype=torch.float32,
    ).unsqueeze(0)

    return F.interpolate(
        tensor,
        size=TEMPORAL_SIZE,
        mode="bilinear",
        align_corners=False,
    )


def normalize_temporal_map(
    prediction,
    epsilon=DEFAULT_NORMALIZATION_EPSILON,
):
    """Normalize each map by its own spatial mean."""

    mean = prediction.mean(
        dim=(-2, -1),
        keepdim=True,
    )

    return prediction / (mean + epsilon)


def build_valid_pixel_mask(
    previous_rgb,
    current_rgb,
    flow,
    occ_thr=DEFAULT_OCCLUSION_THRESHOLD,
):
    """Combine geometric and photometric validity masks."""

    bounds = in_bounds_mask(flow).bool()

    warped_rgb = warp(
        previous_rgb,
        flow,
    )

    photo_error = (
        current_rgb - warped_rgb
    ).abs().mean(
        dim=1,
        keepdim=True,
    )

    photometric = photo_error < occ_thr

    valid = bounds & photometric

    return bounds, valid


def masked_motion_error(
    previous_prediction,
    current_prediction,
    flow,
    valid_mask,
):
    """Calculate mean absolute error over valid pixels."""

    valid_count = int(
        valid_mask.sum().item()
    )

    if valid_count == 0:
        raise ValueError(
            "Cannot calculate error without valid pixels."
        )

    warped_previous = warp(
        previous_prediction,
        flow,
    )

    difference = (
        current_prediction - warped_previous
    ).abs()

    value = float(
        difference[valid_mask].mean().item()
    )

    if not math.isfinite(value) or value < 0:
        raise ValueError(
            "Temporal error must be finite and nonnegative."
        )

    return value


@torch.no_grad()
def evaluate_temporal_transition(
    transition,
    previous_frame,
    current_frame,
    occ_thr=DEFAULT_OCCLUSION_THRESHOLD,
    epsilon=DEFAULT_NORMALIZATION_EPSILON,
    min_valid_pixels=DEFAULT_MIN_VALID_PIXELS,
    compute_tcc=False,
):
    """Evaluate raw and normalized MC error on one transition.

    Predictions and RGB frames are resized to the shared
    temporal evaluation grid. Flow must already use pixels
    at that resolution.

    Both metrics use exactly the same model-independent
    geometric and photometric validity mask.
    """

    occ_thr, epsilon, min_valid_pixels = (
        validate_temporal_parameters(
            occ_thr,
            epsilon,
            min_valid_pixels,
        )
    )

    validate_transition_frames(
        transition,
        previous_frame,
        current_frame,
    )

    total_pixels = (
        TEMPORAL_HEIGHT * TEMPORAL_WIDTH
    )

    result = {
        "raw_mc_error": None,
        "normalized_mc_error": None,
        "temporal_status": "skipped",
        "temporal_exclusion_reason": None,
        "total_pixels": total_pixels,
        "in_bounds_pixels": None,
        "valid_pixels": None,
        "valid_pixel_fraction": None,
        "tcc": None,
        "tcc_status": "disabled",
        "tcc_exclusion_reason": None,
        "gt_tcc": None,
        "gt_tcc_status": "disabled",
        "gt_tcc_exclusion_reason": None,
    }

    if type(compute_tcc) is not bool:
        raise TypeError("compute_tcc must be boolean.")

    def finalize():
        if compute_tcc and result["temporal_status"] == "skipped":
            for metric in TCC_METRIC_NAMES:
                result[f"{metric}_status"] = "skipped"
                result[f"{metric}_exclusion_reason"] = (
                    result["temporal_exclusion_reason"]
                )
        return result

    if transition.is_scene_cut:
        result["temporal_exclusion_reason"] = (
            "scene_cut"
        )
        return finalize()

    if not transition.has_flow:
        result["temporal_exclusion_reason"] = (
            "missing_flow"
        )
        return finalize()

    flow = transition.flow.detach().to(
        device="cpu",
        dtype=torch.float32,
    ).unsqueeze(0)

    previous_rgb = resize_temporal_tensor(
        previous_frame.rgb
    )

    current_rgb = resize_temporal_tensor(
        current_frame.rgb
    )

    bounds, valid_mask = build_valid_pixel_mask(
        previous_rgb,
        current_rgb,
        flow,
        occ_thr,
    )

    in_bounds_count = int(
        bounds.sum().item()
    )

    valid_count = int(
        valid_mask.sum().item()
    )

    result["in_bounds_pixels"] = in_bounds_count
    result["valid_pixels"] = valid_count

    result["valid_pixel_fraction"] = (
        valid_count / total_pixels
    )

    if in_bounds_count == 0:
        result["temporal_exclusion_reason"] = (
            "no_in_bounds_pixels"
        )
        return finalize()

    if valid_count == 0:
        result["temporal_exclusion_reason"] = (
            "no_photometrically_valid_pixels"
        )
        return finalize()

    if valid_count < min_valid_pixels:
        result["temporal_exclusion_reason"] = (
            "insufficient_valid_pixels"
        )
        return finalize()

    previous_prediction = resize_temporal_tensor(
        transition.previous.prediction
    )

    current_prediction = resize_temporal_tensor(
        transition.current.prediction
    )

    raw_error = masked_motion_error(
        previous_prediction,
        current_prediction,
        flow,
        valid_mask,
    )

    previous_normalized = normalize_temporal_map(
        previous_prediction,
        epsilon,
    )

    current_normalized = normalize_temporal_map(
        current_prediction,
        epsilon,
    )

    normalized_error = masked_motion_error(
        previous_normalized,
        current_normalized,
        flow,
        valid_mask,
    )

    result["raw_mc_error"] = raw_error
    result["normalized_mc_error"] = normalized_error
    result["temporal_status"] = "valid"

    if compute_tcc:
        result.update(
            evaluate_tcc_pair(
                transition,
                previous_frame,
                current_frame,
                flow,
                valid_mask,
            )
        )

    return finalize()
