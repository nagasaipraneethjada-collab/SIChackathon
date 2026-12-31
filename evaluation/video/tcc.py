"""Motion-compensated temporal correlation coefficient."""

import math

import torch

from motion.optical_flow import warp


TCC_METRIC_NAMES = ("tcc", "gt_tcc")


@torch.no_grad()
def masked_pearson(current, warped_previous, valid_mask):
    """Pearson correlation over shared valid pixels."""

    if current.shape != warped_previous.shape:
        raise ValueError("Map shapes must match.")

    if current.shape != valid_mask.shape:
        raise ValueError("Mask shape must match maps.")

    if valid_mask.dtype != torch.bool:
        raise TypeError("Validity mask must be boolean.")

    x = current[valid_mask].to(torch.float64)
    y = warped_previous[valid_mask].to(torch.float64)

    if x.numel() < 2:
        return None, "insufficient_correlation_pixels"

    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite current map.")

    if not torch.isfinite(y).all():
        raise ValueError("Nonfinite previous map.")

    if x.max() == x.min() or y.max() == y.min():
        return None, "constant_map"

    x = x - x.mean()
    y = y - y.mean()

    denominator = (
        torch.linalg.vector_norm(x)
        * torch.linalg.vector_norm(y)
    )

    if denominator.item() == 0:
        return None, "constant_map"

    value = float(
        torch.dot(x, y).div(denominator).item()
    )

    if not math.isfinite(value):
        raise ValueError("Nonfinite correlation.")

    return max(-1.0, min(1.0, value)), None


@torch.no_grad()
def motion_compensated_tcc(
    previous_map,
    current_map,
    flow,
    valid_mask,
):
    """Correlate current and motion-compensated previous maps."""

    if previous_map is None or current_map is None:
        return None, "missing_ground_truth"

    from evaluation.video.temporal_metrics import (
        resize_temporal_tensor,
    )

    previous = resize_temporal_tensor(previous_map)
    current = resize_temporal_tensor(current_map)

    warped_previous = warp(previous, flow)

    # Constant source maps remain mathematically constant
    # under interpolation. Avoid numerical warp artifacts.
    if int(valid_mask.sum().item()) < 2:
        return None, "insufficient_correlation_pixels"

    if previous.max() == previous.min():
        return None, "constant_map"

    return masked_pearson(
        current,
        warped_previous,
        valid_mask,
    )


@torch.no_grad()
def evaluate_tcc_pair(
    transition,
    previous_frame,
    current_frame,
    flow,
    valid_mask,
):
    """Calculate prediction and ground-truth TCC."""

    prediction_value, prediction_reason = (
        motion_compensated_tcc(
            transition.previous.prediction,
            transition.current.prediction,
            flow,
            valid_mask,
        )
    )

    gt_value, gt_reason = motion_compensated_tcc(
        previous_frame.saliency,
        current_frame.saliency,
        flow,
        valid_mask,
    )

    return {
        "tcc": prediction_value,
        "tcc_status": (
            "valid" if prediction_reason is None
            else "skipped"
        ),
        "tcc_exclusion_reason": prediction_reason,
        "gt_tcc": gt_value,
        "gt_tcc_status": (
            "valid" if gt_reason is None
            else "skipped"
        ),
        "gt_tcc_exclusion_reason": gt_reason,
    }
