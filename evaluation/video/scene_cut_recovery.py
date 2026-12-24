"""Scene-cut recovery evaluation.

Recovery definition follows Person 2's implementation at commit
00a0731226231133fbdf745abf3d3ae68f36b6e1.

Adds explicit observation-window handling, validation,
normalization and recovery outcome reporting.
"""

import math
import numbers

import torch

from evaluation.video.contracts import MODEL_SIZE


DEFAULT_RECOVERY_TOLERANCES = (0.05, 0.02)
DEFAULT_CONSECUTIVE_MATCHES = 3
DEFAULT_RECOVERY_TARGET = 2
DEFAULT_EPSILON = 1e-6


RECOVERY_RESULT_FIELDS = (
    "tolerance",
    "consecutive_matches",
    "target_frames",
    "observed_frames",
    "recovery_status",
    "recovery_frames",
    "confirmation_frame_offset",
    "target_met",
    "initial_error",
    "mean_error",
    "final_error",
)


def validate_recovery_parameters(
    tolerance,
    consecutive,
    target_frames,
    epsilon,
):
    """Validate the recovery protocol."""

    for name, value in (
        ("tolerance", tolerance),
        ("epsilon", epsilon),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not math.isfinite(float(value))
            or value <= 0
        ):
            raise ValueError(
                f"{name} must be finite and positive."
            )

    if epsilon > 1:
        raise ValueError("epsilon must not exceed 1.")

    if type(consecutive) is not int or consecutive < 1:
        raise ValueError(
            "consecutive must be a positive integer."
        )

    if type(target_frames) is not int or target_frames < 0:
        raise ValueError(
            "target_frames must be a nonnegative integer."
        )


def validate_prediction_sequence(sequence, name):
    """Validate raw model predictions shaped T,1,H,W."""

    if not isinstance(sequence, torch.Tensor):
        raise TypeError(f"{name} must be a tensor.")

    if (
        sequence.ndim != 4
        or tuple(sequence.shape[1:]) != (1, *MODEL_SIZE)
    ):
        raise ValueError(
            f"{name} must have shape (T, 1, *MODEL_SIZE)."
        )

    if sequence.dtype != torch.float32:
        raise ValueError(
            f"{name} must use float32."
        )

    if not torch.isfinite(sequence).all().item():
        raise ValueError(
            f"{name} contains nonfinite values."
        )

    if (
        (sequence < 0).any().item()
        or (sequence > 1).any().item()
    ):
        raise ValueError(
            f"{name} must contain predictions in [0, 1]."
        )


def normalize_sequence(sequence, epsilon=DEFAULT_EPSILON):
    """Normalize every frame independently."""

    sequence = sequence.detach().cpu()

    return sequence / (
        sequence.mean(
            dim=(1, 2, 3),
            keepdim=True,
        ) + epsilon
    )


@torch.no_grad()
def compute_recovery_errors(
    sal_stitched,
    sal_alone,
    cut_idx,
    epsilon=DEFAULT_EPSILON,
):
    """Return aligned post-cut normalized saliency errors.

    cut_idx is the zero-based position of the first
    frame of the second shot in the stitched sequence.
    """

    validate_recovery_parameters(
        0.05, 3, 2, epsilon
    )

    validate_prediction_sequence(
        sal_stitched,
        "sal_stitched",
    )

    validate_prediction_sequence(
        sal_alone,
        "sal_alone",
    )

    if (
        type(cut_idx) is not int
        or not 1 <= cut_idx < len(sal_stitched)
    ):
        raise ValueError(
            "cut_idx must identify a post-first-frame cut."
        )

    n = min(
        len(sal_stitched) - cut_idx,
        len(sal_alone),
    )

    if n == 0:
        return torch.empty(0, dtype=torch.float32)

    stitched = normalize_sequence(
        sal_stitched[cut_idx:cut_idx + n],
        epsilon,
    )

    alone = normalize_sequence(
        sal_alone[:n],
        epsilon,
    )

    errors = (
        stitched - alone
    ).abs().mean(dim=(1, 2, 3))

    if not torch.isfinite(errors).all().item():
        raise ValueError("Nonfinite recovery errors.")

    return errors


def evaluate_recovery_errors(
    errors,
    tolerance=0.05,
    consecutive=DEFAULT_CONSECUTIVE_MATCHES,
    target_frames=DEFAULT_RECOVERY_TARGET,
):
    """Evaluate one recovery error sequence."""

    validate_recovery_parameters(
        tolerance,
        consecutive,
        target_frames,
        DEFAULT_EPSILON,
    )

    if not isinstance(errors, torch.Tensor):
        raise TypeError("errors must be a tensor.")

    if errors.ndim != 1 or not errors.is_floating_point():
        raise ValueError(
            "errors must be a one-dimensional floating tensor."
        )

    if (
        not torch.isfinite(errors).all().item()
        or (errors < 0).any().item()
    ):
        raise ValueError(
            "Recovery errors must be finite and nonnegative."
        )

    errors = errors.detach().cpu()

    n = len(errors)

    result = {
        "tolerance": float(tolerance),
        "consecutive_matches": consecutive,
        "target_frames": target_frames,
        "observed_frames": n,
        "recovery_status": "insufficient_observation",
        "recovery_frames": None,
        "confirmation_frame_offset": None,
        "target_met": None,
        "initial_error": float(errors[0]) if n else None,
        "mean_error": float(errors.mean()) if n else None,
        "final_error": float(errors[-1]) if n else None,
    }

    if n < consecutive:
        return result

    matches = errors < tolerance

    for j in range(n - consecutive + 1):
        if bool(matches[j:j + consecutive].all()):
            result["recovery_status"] = "recovered"
            result["recovery_frames"] = j
            result["confirmation_frame_offset"] = (
                j + consecutive - 1
            )
            result["target_met"] = j <= target_frames

            return result

    result["recovery_status"] = "not_recovered"

    # To rule out recovery within the target, the
    # observation must include its confirmation window.
    if n >= target_frames + consecutive:
        result["target_met"] = False

    return result


@torch.no_grad()
def evaluate_scene_cut_recovery(
    sal_stitched,
    sal_alone,
    cut_idx,
    tolerances=DEFAULT_RECOVERY_TOLERANCES,
    consecutive=DEFAULT_CONSECUTIVE_MATCHES,
    target_frames=DEFAULT_RECOVERY_TARGET,
    epsilon=DEFAULT_EPSILON,
):
    """Evaluate one known cut at multiple tolerances."""

    if not isinstance(tolerances, (tuple, list)):
        raise TypeError("tolerances must be a list or tuple.")

    if not tolerances:
        raise ValueError("At least one tolerance is required.")

    for tolerance in tolerances:
        validate_recovery_parameters(
            tolerance,
            consecutive,
            target_frames,
            epsilon,
        )

    if len(set(tolerances)) != len(tolerances):
        raise ValueError("Duplicate recovery tolerances.")

    errors = compute_recovery_errors(
        sal_stitched,
        sal_alone,
        cut_idx,
        epsilon,
    )

    return [
        evaluate_recovery_errors(
            errors,
            tolerance=tolerance,
            consecutive=consecutive,
            target_frames=target_frames,
        )
        for tolerance in tolerances
    ]
