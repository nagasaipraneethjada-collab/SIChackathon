"""
Video-aware shuffled AUC evaluation.

Custom cross-video protocol with deterministic
frame-specific negative sampling.
"""

import math

import numpy as np
import torch

from sklearn.metrics import roc_auc_score

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample
)

from evaluation.video.fixation_metrics import (
    classify_fixation_map,
    prepare_fixation_prediction
)

from evaluation.video.fixation_pool import (
    VideoFixationPool,
    InsufficientNegativeCandidates
)


SAUC_PROTOCOL = "custom_cross_video"


def validate_sauc_parameters(repetitions, seed):
    """Validate sampling parameters."""

    if (
        type(repetitions) is not int
        or repetitions <= 0
    ):
        raise ValueError(
            "Repetitions must be a positive integer."
        )

    if (
        type(seed) is not int
        or not 0 <= seed < 2**32
    ):
        raise ValueError(
            "Seed must be an integer in [0, 2**32)."
        )


def create_frame_rng(frame, seed):
    """Create a model-independent frame-specific RNG."""

    if not isinstance(frame, FrameSample):
        raise ValueError(
            "Expected a FrameSample."
        )

    validate_sauc_parameters(1, seed)

    sequence = np.random.SeedSequence([
        seed,
        frame.video_id,
        frame.frame_index
    ])

    return np.random.default_rng(sequence)


@torch.no_grad()
def evaluate_sauc_frame(
    frame,
    prediction,
    pool,
    repetitions=10,
    seed=42
):
    """
    Evaluate custom cross-video shuffled AUC.

    Returns a score, availability status,
    exclusion reason and completed repetitions.
    """

    validate_sauc_parameters(
        repetitions, seed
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

    if not isinstance(pool, VideoFixationPool):
        raise ValueError(
            "Expected a VideoFixationPool."
        )

    if not pool.finalized:
        raise RuntimeError(
            "Fixation pool must be finalized."
        )

    frame.validate()

    prediction.validate_against(frame)

    result = {
        "sauc": None,
        "sauc_status": "skipped",
        "sauc_exclusion_reason": None,
        "sauc_repetitions": 0
    }

    quality = classify_fixation_map(
        frame.fixation_map
    )

    exclusion_reasons = {
        "missing": "missing_fixation_annotation",
        "empty": "empty_fixation_map",
        "all_positive": "no_nonfixation_pixels"
    }

    if quality in exclusion_reasons:

        result["sauc_exclusion_reason"] = (
            exclusion_reasons[quality]
        )

        return result

    resized = prepare_fixation_prediction(
        frame, prediction
    )

    flat_prediction = resized.reshape(-1)

    positive_indices = np.flatnonzero(
        frame.fixation_map
    )

    positive_scores = flat_prediction[
        positive_indices
    ]

    count = len(positive_scores)

    labels = np.concatenate([
        np.ones(count, dtype=np.uint8),
        np.zeros(count, dtype=np.uint8)
    ])

    rng = create_frame_rng(
        frame, seed
    )

    scores = []

    for _ in range(repetitions):

        try:

            negative_indices = pool.sample_negatives(
                frame,
                count=count,
                rng=rng
            )

        except InsufficientNegativeCandidates:

            result["sauc_exclusion_reason"] = (
                "insufficient_negative_candidates"
            )

            return result

        negative_scores = flat_prediction[
            negative_indices
        ]

        combined_scores = np.concatenate([
            positive_scores,
            negative_scores
        ])

        score = float(
            roc_auc_score(
                labels,
                combined_scores
            )
        )

        if (
            not math.isfinite(score)
            or not 0.0 <= score <= 1.0
        ):
            raise ValueError(
                "Invalid shuffled AUC score."
            )

        scores.append(score)

    result["sauc"] = float(
        np.mean(scores, dtype=np.float64)
    )

    result["sauc_status"] = "valid"

    result["sauc_repetitions"] = len(scores)

    return result
