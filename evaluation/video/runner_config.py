"""Validation of shared video evaluation runner settings."""

import math

from evaluation.video.reset_policy import (
    validate_reset_interval,
)
from numbers import Real

from evaluation.video.temporal_metrics import (
    TEMPORAL_METRIC_NAMES,
    validate_temporal_parameters,
)

from evaluation.video.scene_cut_recovery import (
    validate_recovery_parameters,
)

from evaluation.video.shuffled_auc import (
    validate_sauc_parameters,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_names(names, supported, label):
    require(
        isinstance(names, (list, tuple))
        and len(names) > 0,
        f"{label} must be a nonempty sequence.",
    )

    require(
        all(isinstance(name, str) for name in names),
        f"{label} must contain strings.",
    )

    require(
        len(names) == len(set(names)),
        f"Duplicate names in {label}.",
    )

    require(
        set(names).issubset(supported),
        f"Unsupported names in {label}.",
    )


def validate_runner_settings(config):
    """Validate runner parameters, including disabled metrics."""

    validate_reset_interval(
        config["inference"].get("reset_every_frames")
    )

    motion = config.get("motion")

    require(
        isinstance(motion, dict),
        "Missing or invalid motion configuration.",
    )

    flow = motion.get("optical_flow")
    scene = motion.get("scene_detection")

    require(
        isinstance(flow, dict),
        "Missing optical flow configuration.",
    )

    require(
        isinstance(scene, dict),
        "Missing scene detection configuration.",
    )

    require(
        flow.get("algorithm") == "farneback",
        "Only Farneback optical flow is supported.",
    )

    require(
        flow.get("direction") == "current_to_previous",
        "Unsupported optical flow direction.",
    )

    require(
        flow.get("precision") == "float32",
        "Evaluation flow must use float32.",
    )

    for key, expected in (
        ("feature_height", 6),
        ("feature_width", 8),
        ("evaluation_height", 48),
        ("evaluation_width", 64),
    ):
        value = flow.get(key)

        require(
            type(value) is int and value == expected,
            f"Invalid optical flow dimension: {key}",
        )

    require(
        scene.get("algorithm") == "histogram",
        "Unsupported scene detection algorithm.",
    )

    threshold = scene.get("threshold")

    require(
        isinstance(threshold, Real)
        and not isinstance(threshold, bool)
        and math.isfinite(threshold)
        and 0 < threshold <= 1,
        "Scene detection threshold must be in (0, 1].",
    )

    require(
        scene.get("reset_at_video_start") is True,
        "Scene detector must reset at video boundaries.",
    )

    require(
        scene.get("reset_on_detected_cut") is True,
        "Default temporal inference must reset on cuts.",
    )

    metrics = config["metrics"]

    for section in (
        "spatial", "fixation", "temporal", "scene_cut"
    ):
        require(
            isinstance(metrics.get(section), dict),
            f"Missing metric section: {section}",
        )

        require(
            type(metrics[section].get("enabled")) is bool,
            f"Invalid enabled flag: {section}",
        )

    spatial = metrics["spatial"]

    require(
        spatial["enabled"] is True,
        "Initial runner requires spatial metrics.",
    )

    validate_names(
        spatial["names"],
        {"cc", "sim", "kl", "mse"},
        "spatial metrics",
    )

    fixation = metrics["fixation"]

    validate_names(
        fixation["names"],
        {"nss", "fixation_auc", "sauc"},
        "fixation metrics",
    )

    require(
        fixation["resolution"] == "annotation",
        "Fixation metrics require annotation resolution.",
    )

    sauc = fixation["sauc"]

    require(
        sauc["protocol"] == "custom_cross_video",
        "Unsupported sAUC protocol.",
    )

    require(
        sauc["exclude_same_video"] is True,
        "sAUC must exclude the current video.",
    )

    require(
        sauc["exclude_positive_pixels"] is True,
        "sAUC must exclude positive pixels.",
    )

    validate_sauc_parameters(
        sauc["repetitions"],
        sauc["seed"],
    )

    temporal = metrics["temporal"]

    validate_names(
        temporal["names"],
        set(TEMPORAL_METRIC_NAMES),
        "temporal metrics",
    )

    require(
        type(temporal["height"]) is int
        and type(temporal["width"]) is int
        and (temporal["height"], temporal["width"])
        == (48, 64),
        "Temporal metric resolution must be 48 x 64.",
    )

    require(
        temporal["normalization"] == "per_frame_mean",
        "Unsupported temporal normalization.",
    )

    require(
        temporal["exclude_scene_cuts"] is True,
        "Temporal metrics must exclude scene cuts.",
    )

    require(
        temporal["exclude_invalid_transitions"] is True,
        "Invalid transitions must be excluded.",
    )

    validate_temporal_parameters(
        temporal.get("photometric_threshold"),
        temporal.get("normalization_epsilon"),
        temporal.get("min_valid_pixels"),
    )

    recovery = metrics["scene_cut"]

    tolerances = recovery.get("recovery_tolerances")

    require(
        isinstance(tolerances, (list, tuple))
        and len(tolerances) > 0,
        "Recovery tolerances must be nonempty.",
    )

    for tolerance in tolerances:
        validate_recovery_parameters(
            tolerance,
            recovery.get("consecutive_matches"),
            recovery.get("target_frames"),
            recovery.get("normalization_epsilon"),
        )

    require(
        len(tolerances) == len(set(tolerances)),
        "Duplicate recovery tolerances.",
    )

    return config
