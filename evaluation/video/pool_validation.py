
"""Validate fixation-pool and evaluation-pass coverage."""

from collections import Counter


def validate_fixation_pool_coverage(result):
    """Check that the fixation pool matches evaluated frames."""

    settings = result.settings
    metadata = result.fixation_pool_metadata

    if not isinstance(metadata, dict):
        raise TypeError("Fixation pool metadata must be a dictionary.")

    if not settings.requires_fixation_pool:

        if metadata.get("enabled", False) is not False:
            raise ValueError(
                "Unexpected enabled fixation pool."
            )

        return

    if metadata.get("enabled") is not True:
        raise ValueError("Required fixation pool is missing.")

    if metadata.get("finalized") is not True:
        raise ValueError("Fixation pool is not finalized.")

    if metadata.get("protocol") != "custom_cross_video":
        raise ValueError("Fixation pool protocol mismatch.")

    expected = {
        "selected_video_ids": list(settings.video_ids),
        "processed_videos": result.progress.total_videos,
        "processed_frames": result.progress.total_frames,
        "frames_per_video": dict(
            result.progress.frames_per_video
        ),
        "repetitions": settings.sauc_repetitions,
        "seed": settings.sauc_seed,
        "exclude_same_video": True,
        "exclude_positive_pixels": True,
    }

    for field, value in expected.items():

        if metadata.get(field) != value:
            raise ValueError(
                f"Fixation pool coverage mismatch: {field}"
            )

    # Count each evaluated frame once, not once per model.
    reference_model = settings.model_names[0]

    records = [
        record
        for record in result.frame_records
        if record["model_name"] == reference_model
    ]

    quality_counts = Counter({
        "missing": 0,
        "empty": 0,
        "all_positive": 0,
        "valid": 0,
    })

    contributing_videos = set()
    contributing_frames = 0
    total_points = 0

    for record in records:

        quality = record["fixation_quality"]

        if quality not in quality_counts:
            raise ValueError(
                f"Invalid fixation quality: {quality}"
            )

        quality_counts[quality] += 1

        if quality == "valid":

            count = record["fixation_count"]

            if type(count) is not int or count <= 0:
                raise ValueError(
                    "Invalid contributing fixation count."
                )

            contributing_frames += 1

            contributing_videos.add(
                record["video_id"]
            )

            total_points += count

    if total_points == 0:
        expected_status = "empty_pool"

    elif len(contributing_videos) < 2:
        expected_status = "insufficient_video_coverage"

    else:
        expected_status = "ready"

    expected_pool = {
        "fixation_quality_counts": dict(quality_counts),
        "contributing_frames": contributing_frames,
        "contributing_videos": len(contributing_videos),
        "total_points": total_points,
        "status": expected_status,
    }

    for field, value in expected_pool.items():

        if metadata.get(field) != value:
            raise ValueError(
                f"Fixation pool coverage mismatch: {field}"
            )
