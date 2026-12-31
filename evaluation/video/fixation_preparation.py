
"""Prepare a shared fixation pool before video evaluation."""

from time import perf_counter

from evaluation.video.fixation_pool import (
    VideoFixationPool,
)

from evaluation.video.fixation_metrics import (
    classify_fixation_map,
)

from evaluation.video.runner_contracts import (
    RunnerSettings,
    RunnerProgress,
)


def prepare_fixation_pool(
    settings,
    frames,
):
    """Build a shared cross-video fixation pool.

    Returns
    -------
    pool:
        Finalized VideoFixationPool, or None
        when sAUC is not requested.

    metadata:
        Preparation status, coverage and
        reproducibility information.
    """

    if not isinstance(
        settings,
        RunnerSettings,
    ):

        raise TypeError(
            "settings must be RunnerSettings."
        )

    if not settings.requires_fixation_pool:

        return None, {
            "enabled": False,
            "status": "not_requested",
            "protocol": None,
            "preparation_seconds": 0.0,
        }

    start = perf_counter()

    pool = VideoFixationPool()

    progress = RunnerProgress(settings)

    quality_counts = {
        "missing": 0,
        "empty": 0,
        "all_positive": 0,
        "valid": 0,
    }

    contributing_frames = 0

    for frame in frames:

        progress.observe(frame)

        quality = classify_fixation_map(
            frame.fixation_map
        )

        quality_counts[quality] += 1

        contributed = pool.add_frame(frame)

        if contributed:

            contributing_frames += 1

    progress.validate_complete()

    pool.finalize()

    if not pool.finalized:

        raise RuntimeError(
            "Fixation pool was not finalized."
        )

    if pool.frame_count != progress.total_frames:

        raise RuntimeError(
            "Fixation pool frame coverage mismatch."
        )

    if contributing_frames != quality_counts["valid"]:

        raise RuntimeError(
            "Fixation contribution count mismatch."
        )

    if sum(quality_counts.values()) != progress.total_frames:

        raise RuntimeError(
            "Fixation quality count mismatch."
        )

    if pool.total_points == 0:

        status = "empty_pool"

    elif pool.video_count < 2:

        status = "insufficient_video_coverage"

    else:

        status = "ready"

    metadata = {
        "enabled": True,
        "status": status,
        "protocol": "custom_cross_video",
        "finalized": pool.finalized,
        "selected_video_ids": list(
            settings.video_ids
        ),
        "processed_videos": (
            progress.total_videos
        ),
        "processed_frames": (
            progress.total_frames
        ),
        "frames_per_video": dict(
            progress.frames_per_video
        ),
        "contributing_videos": (
            pool.video_count
        ),
        "contributing_frames": (
            contributing_frames
        ),
        "fixation_quality_counts": (
            quality_counts
        ),
        "total_points": pool.total_points,
        "memory_bytes": pool.memory_bytes,
        "repetitions": settings.sauc_repetitions,
        "seed": settings.sauc_seed,
        "exclude_same_video": True,
        "exclude_positive_pixels": True,
        "preparation_seconds": (
            perf_counter() - start
        ),
    }

    return pool, metadata
