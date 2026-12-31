"""
Numerical quality classification for saliency maps.

Annotation degeneracy and prediction degeneracy
are tracked separately.
"""

import torch

from evaluation.video.contracts import (
    MODEL_SIZE,
    validate_tensor
)


MAP_QUALITY_STATUSES = (
    "missing",
    "all_zero",
    "constant",
    "nonconstant"
)


@torch.no_grad()
def classify_saliency_map(saliency):
    """
    Classify a model-resolution saliency map.

    Returns
    -------
    str
        missing, all_zero, constant or nonconstant.

    Notes
    -----
    Exact equality is used for degeneracy checks.
    Invalid tensors raise ValueError.
    """

    if saliency is None:
        return "missing"

    validate_tensor(
        saliency,
        (1, *MODEL_SIZE),
        "Saliency map"
    )

    saliency = saliency.detach()

    minimum = saliency.min().item()
    maximum = saliency.max().item()

    if maximum == 0.0:
        return "all_zero"

    if minimum == maximum:
        return "constant"

    return "nonconstant"


def get_spatial_exclusion_reason(target_status):
    """
    Determine whether ground truth is eligible
    for the common spatial evaluation protocol.
    """

    if target_status not in MAP_QUALITY_STATUSES:
        raise ValueError(
            f"Unsupported map quality status: "
            f"{target_status}"
        )

    reasons = {
        "missing": "missing_saliency",
        "all_zero": "empty_saliency",
        "constant": "constant_saliency",
        "nonconstant": None
    }

    return reasons[target_status]
