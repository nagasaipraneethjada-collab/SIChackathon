
"""Validate shared metadata across evaluation models."""

import math


SHARED_FRAME_FIELDS = (
    "frame_id",
    "timestamp_seconds",
    "original_height",
    "original_width",
    "is_scene_cut",
    "has_saliency",
    "has_fixation_annotation",
    "fixation_count",
    "saliency_quality",
    "fixation_quality",
)


SHARED_TRANSITION_FIELDS = (
    "transition_id",
    "previous_timestamp_seconds",
    "current_timestamp_seconds",
    "is_scene_cut",
    "has_flow",
    "flow_direction",
    "temporal_status",
    "temporal_exclusion_reason",
    "total_pixels",
    "in_bounds_pixels",
    "valid_pixels",
    "valid_pixel_fraction",
)


def validate_timestamp(value):

    if value is None:
        return

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(
            "Invalid timestamp metadata."
        )


def validate_shared_fields(
    reference,
    candidate,
    fields,
    identity,
    record_type,
):

    for field in fields:

        if reference[field] != candidate[field]:

            raise ValueError(
                f"Shared {record_type} metadata mismatch: "
                f"{identity}, field={field}"
            )


def validate_shared_frame_metadata(
    records,
    progress,
):
    """Validate frame metadata and scene-cut counts."""

    shared_frames = {}

    scene_cut_counts = {
        video_id: 0
        for video_id in progress.frames_per_video
    }

    for record in records:

        video_id = record["video_id"]

        frame_index = record["frame_index"]

        identity = (video_id, frame_index)

        expected_frame_id = (
            f"{video_id:04d}_{frame_index:06d}"
        )

        if record["frame_id"] != expected_frame_id:

            raise ValueError(
                f"Invalid formatted frame ID: {identity}"
            )

        validate_timestamp(
            record["timestamp_seconds"]
        )

        for field in (
            "original_height",
            "original_width",
        ):

            if (
                type(record[field]) is not int
                or record[field] <= 0
            ):

                raise ValueError(
                    f"Invalid annotation dimensions: "
                    f"{identity}"
                )

        for field in (
            "is_scene_cut",
            "has_saliency",
            "has_fixation_annotation",
        ):

            if type(record[field]) is not bool:

                raise ValueError(
                    f"Invalid frame boolean metadata: "
                    f"{identity}, field={field}"
                )

        if (
            frame_index == 1
            and record["is_scene_cut"]
        ):

            raise ValueError(
                "First frame cannot be a scene cut."
            )

        fixation_count = record["fixation_count"]

        if record["has_fixation_annotation"]:

            if (
                type(fixation_count) is not int
                or fixation_count < 0
                or fixation_count
                > record["original_height"]
                * record["original_width"]
            ):

                raise ValueError(
                    f"Invalid fixation count: {identity}"
                )

        elif fixation_count is not None:

            raise ValueError(
                f"Unexpected fixation count: {identity}"
            )

        if identity in shared_frames:

            validate_shared_fields(
                shared_frames[identity],
                record,
                SHARED_FRAME_FIELDS,
                identity,
                "frame",
            )

        else:

            shared_frames[identity] = record

            if record["is_scene_cut"]:

                scene_cut_counts[video_id] += 1

    if scene_cut_counts != progress.scene_cuts_per_video:

        raise ValueError(
            "Scene-cut count mismatch with runner progress."
        )

    for video_id, count in progress.frames_per_video.items():

        previous_timestamp = None

        for frame_index in range(1, count + 1):

            timestamp = shared_frames[
                (video_id, frame_index)
            ]["timestamp_seconds"]

            if timestamp is not None:

                if (
                    previous_timestamp is not None
                    and timestamp < previous_timestamp
                ):

                    raise ValueError(
                        "Frame timestamps must be "
                        "nondecreasing within a video."
                    )

                previous_timestamp = timestamp

    return shared_frames


def validate_shared_transition_metadata(
    records,
    shared_frames,
):
    """Validate shared motion metadata and frame alignment."""

    shared_transitions = {}

    for record in records:

        video_id = record["video_id"]

        previous_index = record[
            "previous_frame_index"
        ]

        current_index = record[
            "current_frame_index"
        ]

        identity = (
            video_id,
            previous_index,
            current_index,
        )

        expected_transition_id = (
            f"{video_id:04d}_"
            f"{previous_index:06d}_"
            f"{current_index:06d}"
        )

        if (
            record["transition_id"]
            != expected_transition_id
        ):

            raise ValueError(
                f"Invalid formatted transition ID: "
                f"{identity}"
            )

        previous_frame = shared_frames[
            (video_id, previous_index)
        ]

        current_frame = shared_frames[
            (video_id, current_index)
        ]

        validate_timestamp(
            record["previous_timestamp_seconds"]
        )

        validate_timestamp(
            record["current_timestamp_seconds"]
        )

        if (
            record["previous_timestamp_seconds"]
            != previous_frame["timestamp_seconds"]
        ):

            raise ValueError(
                f"Previous frame timestamp mismatch: "
                f"{identity}"
            )

        if (
            record["current_timestamp_seconds"]
            != current_frame["timestamp_seconds"]
        ):

            raise ValueError(
                f"Current frame timestamp mismatch: "
                f"{identity}"
            )

        for field in ("is_scene_cut", "has_flow"):

            if type(record[field]) is not bool:

                raise ValueError(
                    f"Invalid transition boolean metadata: "
                    f"{identity}, field={field}"
                )

        if (
            record["is_scene_cut"]
            != current_frame["is_scene_cut"]
        ):

            raise ValueError(
                f"Transition scene-cut mismatch: "
                f"{identity}"
            )

        if (
            record["flow_direction"]
            != "current_to_previous"
        ):

            raise ValueError(
                f"Invalid transition flow direction: "
                f"{identity}"
            )

        if identity in shared_transitions:

            validate_shared_fields(
                shared_transitions[identity],
                record,
                SHARED_TRANSITION_FIELDS,
                identity,
                "transition",
            )

        else:

            shared_transitions[identity] = record

    return shared_transitions


def validate_evaluation_metadata(
    frame_records,
    transition_records,
    progress,
):
    """Validate metadata after exact identity validation."""

    shared_frames = validate_shared_frame_metadata(
        frame_records,
        progress,
    )

    validate_shared_transition_metadata(
        transition_records,
        shared_frames,
    )
