
from pathlib import Path

import numpy as np
import torch
import yaml

from evaluation.video.runner_config import (
    validate_runner_settings,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CONFIG = (
    PROJECT_ROOT / "configs/video_evaluation.yaml"
)


def resolve_project_path(path):
    """
    Resolve relative paths against the project root.
    """

    if path is None:
        return None

    path = Path(path).expanduser()

    if path.is_absolute():
        return path.resolve()

    return (PROJECT_ROOT / path).resolve()


def require(condition, message):
    """
    Raise a configuration error when validation fails.
    """

    if not condition:
        raise ValueError(message)


def get_video_ids(config, split=None):
    """
    Return the video IDs belonging to a configured split.
    """

    dataset = config["dataset"]

    if split is None:
        split = dataset["split"]

    splits = dataset["splits"]

    require(
        split in splits,
        f"Unknown dataset split: {split}"
    )

    first = splits[split]["first_video"]
    last = splits[split]["last_video"]

    require(
        type(first) is int and type(last) is int,
        f"Video IDs must be integers: {split}"
    )

    require(
        1 <= first <= last <= 1000,
        f"Invalid video range: {split}"
    )

    return list(range(first, last + 1))


def get_device(config):
    """
    Select the requested inference device.
    """

    requested = config["inference"]["device"]

    if requested == "auto":

        if torch.cuda.is_available():
            return torch.device("cuda")

        if torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    if requested == "cuda":

        require(
            torch.cuda.is_available(),
            "CUDA requested but unavailable."
        )

    elif requested == "mps":

        require(
            torch.backends.mps.is_available(),
            "MPS requested but unavailable."
        )

    elif requested != "cpu":

        raise ValueError(
            f"Unsupported device: {requested}"
        )

    return torch.device(requested)


def get_enabled_models(config):
    """
    Return configurations of enabled models.
    """

    return {
        name: settings
        for name, settings in config["models"].items()
        if settings["enabled"]
    }


def validate_config(config, check_weights=True):
    """
    Validate the initial common evaluation configuration.

    Dataset availability is checked separately by
    the future dataset loader.
    """

    require(
        isinstance(config, dict),
        "Configuration must be a dictionary."
    )

    required_sections = [
        "experiment",
        "dataset",
        "preprocessing",
        "inference",
        "models",
        "metrics",
        "aggregation",
        "output"
    ]

    for section in required_sections:

        require(
            section in config
            and isinstance(config[section], dict),
            f"Missing or invalid section: {section}"
        )

    # Experiment settings

    seed = config["experiment"]["seed"]

    require(
        type(seed) is int and 0 <= seed < 2**32,
        "Seed must be a valid nonnegative integer."
    )

    # Dataset and split settings

    dataset = config["dataset"]

    require(
        dataset["name"] == "DHF1K",
        "Only DHF1K is supported initially."
    )

    for split in dataset["splits"]:
        get_video_ids(config, split)

    get_video_ids(config)

    split_pairs = [
        ("pilot_train", "pilot_validation"),
        ("official_train", "official_validation"),
        ("official_train", "official_test"),
        ("official_validation", "official_test")
    ]

    for first, second in split_pairs:

        first_ids = set(get_video_ids(config, first))
        second_ids = set(get_video_ids(config, second))

        require(
            first_ids.isdisjoint(second_ids),
            f"Overlapping splits: {first}, {second}"
        )

    require(
        dataset["frame_index_base"] == 1,
        "Frame annotation indexing must be one-based."
    )

    require(
        type(dataset["frame_stride"]) is int
        and dataset["frame_stride"] == 1,
        "Initial evaluation requires frame stride 1."
    )

    for key in [
        "max_videos",
        "max_frames_per_video"
    ]:

        value = dataset[key]

        require(
            value is None
            or (type(value) is int and value > 0),
            f"{key} must be null or a positive integer."
        )

    # Preprocessing settings

    prep = config["preprocessing"]

    height = prep["image_height"]
    width = prep["image_width"]

    require(
        (height, width) == (192, 256),
        "Initial model resolution must be 192 x 256."
    )

    require(
        prep["color_format"] == "RGB",
        "Input colour format must be RGB."
    )

    require(
        prep["pixel_range"] == [0.0, 1.0],
        "Input pixel range must be [0, 1]."
    )

    require(
        prep["resize_interpolation"] == "area",
        "Initial video resizing must use area interpolation."
    )

    require(
        prep["aspect_ratio_policy"] == "direct_resize",
        "Unsupported aspect ratio policy."
    )

    normalization = prep["normalization"]

    require(
        normalization["location"] == "model_adapter",
        "Normalization must occur in the model adapter."
    )

    mean = np.asarray(
        normalization["mean"], dtype=float
    )

    std = np.asarray(
        normalization["std"], dtype=float
    )

    require(
        mean.shape == (3,) and std.shape == (3,),
        "Normalization requires three RGB channels."
    )

    require(
        np.isfinite(mean).all()
        and np.isfinite(std).all()
        and (std > 0).all(),
        "Invalid normalization values."
    )

    require(
        np.allclose(mean, [0.485, 0.456, 0.406])
        and np.allclose(std, [0.229, 0.224, 0.225]),
        "Normalization must match the trained model."
    )

    # Inference settings

    inference = config["inference"]

    require(
        inference["precision"] == "float32",
        "Only float32 inference is supported initially."
    )

    require(
        inference["batch_size"] == 1,
        "Sequential evaluation requires batch size 1."
    )

    require(
        inference["continuous_video"] is True,
        "Continuous video inference is required."
    )

    require(
        inference["reset_at_video_start"] is True,
        "Temporal state must reset at video boundaries."
    )

    require(
        inference["use_inference_mode"] is True,
        "Evaluation must use inference mode."
    )

    get_device(config)

    # Model settings

    for name, model in config["models"].items():

        require(
            type(model["enabled"]) is bool,
            f"Invalid enabled flag: {name}"
        )

    enabled_models = get_enabled_models(config)

    require(
        len(enabled_models) > 0,
        "At least one model must be enabled."
    )

    for name, model in enabled_models.items():

        require(
            model["type"] in ["spatial", "temporal"],
            f"Unsupported model type: {name}"
        )

        require(
            isinstance(model["weights"], str)
            and bool(model["weights"].strip()),
            f"Missing weights path: {name}"
        )

        if check_weights:

            weights = resolve_project_path(
                model["weights"]
            )

            require(
                weights.is_file(),
                f"Model weights not found: {weights}"
            )

    # Spatial metric settings

    metrics = config["metrics"]

    spatial = metrics["spatial"]

    supported_spatial = {
        "cc", "sim", "kl", "mse"
    }

    require(
        spatial["resolution"] == "model",
        "Initial spatial metrics use model resolution."
    )

    require(
        len(spatial["names"]) > 0
        and set(spatial["names"]).issubset(
            supported_spatial
        ),
        "Unsupported spatial metric."
    )

    # Fixation metric settings

    fixation = metrics["fixation"]

    require(
        fixation["missing_policy"] == "skip_and_record",
        "Unsupported missing fixation policy."
    )

    if fixation["enabled"]:

        require(
            bool(dataset["paths"]["fixation_maps"]),
            "Fixation annotation path is required."
        )

        require(
            fixation["resolution"] == "annotation",
            "Fixation metrics require annotation resolution."
        )

        require(
            set(fixation["names"]).issubset(
                {"nss", "fixation_auc", "sauc"}
            ),
            "Unsupported fixation metric."
        )

        sauc = fixation["sauc"]

        require(
            type(sauc["repetitions"]) is int
            and sauc["repetitions"] > 0,
            "sAUC repetitions must be positive."
        )

    # Temporal metric settings

    temporal = metrics["temporal"]

    if temporal["enabled"]:

        require(
            (temporal["height"], temporal["width"])
            == (48, 64),
            "Initial temporal resolution must be 48 x 64."
        )

        require(
            temporal["normalization_epsilon"] > 0,
            "Temporal normalization epsilon must be positive."
        )

    # Output settings

    require(
        bool(config["output"]["directory"]),
        "Output directory must be specified."
    )

    # Shared runner and metric protocol settings
    try:
        validate_runner_settings(config)
    except TypeError as exc:
        raise ValueError(
            f"Invalid runner configuration: {exc}"
        ) from exc

    return config


def load_config(path=None, check_weights=True):
    """
    Load and validate a YAML evaluation configuration.
    """

    if path is None:
        path = DEFAULT_CONFIG

    path = resolve_project_path(path)

    if not path.is_file():

        raise FileNotFoundError(
            f"Configuration not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:

        config = yaml.safe_load(file)

    return validate_config(
        config,
        check_weights=check_weights
    )
