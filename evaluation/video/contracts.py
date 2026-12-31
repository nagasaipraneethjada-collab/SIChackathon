
from dataclasses import dataclass
from typing import Optional
import math

import numpy as np
import torch


MODEL_HEIGHT = 192
MODEL_WIDTH = 256
MODEL_SIZE = (MODEL_HEIGHT, MODEL_WIDTH)


def require(condition, message):
    """
    Raise a data contract validation error.
    """

    if not condition:
        raise ValueError(message)


def validate_tensor(
    tensor,
    expected_shape,
    name,
    check_range=True
):
    """
    Validate a float32 tensor with a fixed shape.
    """

    require(
        isinstance(tensor, torch.Tensor),
        f"{name} must be a PyTorch tensor."
    )

    require(
        tuple(tensor.shape) == expected_shape,
        f"{name} must have shape {expected_shape}, "
        f"received {tuple(tensor.shape)}."
    )

    require(
        tensor.dtype == torch.float32,
        f"{name} must use float32."
    )

    require(
        torch.isfinite(tensor).all().item(),
        f"{name} contains nonfinite values."
    )

    if check_range:

        minimum = tensor.min().item()
        maximum = tensor.max().item()

        require(
            minimum >= 0.0 and maximum <= 1.0,
            f"{name} must contain values in [0, 1]."
        )


def validate_original_size(original_size):
    """
    Validate original image dimensions.
    """

    require(
        isinstance(original_size, tuple)
        and len(original_size) == 2,
        "original_size must be a (height, width) tuple."
    )

    height, width = original_size

    require(
        type(height) is int
        and type(width) is int
        and height > 0
        and width > 0,
        "Original dimensions must be positive integers."
    )


def validate_fixation_map(
    fixation_map,
    original_size
):
    """
    Validate a binary fixation annotation.

    Empty fixation maps are allowed because
    fixation metrics may be unavailable for
    individual video frames.
    """

    require(
        isinstance(fixation_map, np.ndarray),
        "Fixation map must be a NumPy array."
    )

    require(
        fixation_map.ndim == 2,
        "Fixation map must be two-dimensional."
    )

    require(
        fixation_map.shape == original_size,
        "Fixation map must match original resolution."
    )

    require(
        np.isin(fixation_map, [0, 1]).all(),
        "Fixation map must contain binary values."
    )


@dataclass
class FrameSample:
    """
    Common frame representation for video evaluation.

    RGB input is float32 in [0, 1].
    ImageNet normalization is not applied here.

    Ground-truth saliency is represented at model
    resolution.

    Fixation annotations remain at original
    annotation resolution.
    """

    video_id: int
    frame_index: int

    rgb: torch.Tensor

    original_size: tuple[int, int]

    saliency: Optional[torch.Tensor] = None

    fixation_map: Optional[np.ndarray] = None

    is_scene_cut: bool = False

    timestamp_seconds: Optional[float] = None

    def validate(self):
        """
        Validate all frame fields.
        """

        require(
            type(self.video_id) is int
            and 1 <= self.video_id <= 1000,
            "Video ID must be between 1 and 1000."
        )

        require(
            type(self.frame_index) is int
            and self.frame_index >= 1,
            "Frame index must be a positive integer."
        )

        validate_original_size(
            self.original_size
        )

        validate_tensor(
            self.rgb,
            (3, MODEL_HEIGHT, MODEL_WIDTH),
            "RGB frame"
        )

        if self.saliency is not None:

            validate_tensor(
                self.saliency,
                (1, MODEL_HEIGHT, MODEL_WIDTH),
                "Ground-truth saliency"
            )

        if self.fixation_map is not None:

            validate_fixation_map(
                self.fixation_map,
                self.original_size
            )

        require(
            type(self.is_scene_cut) is bool,
            "Scene-cut flag must be boolean."
        )

        if self.timestamp_seconds is not None:

            require(
                type(self.timestamp_seconds)
                in (int, float),
                "Timestamp must be numeric."
            )

            require(
                math.isfinite(self.timestamp_seconds)
                and self.timestamp_seconds >= 0,
                "Timestamp must be finite and nonnegative."
            )

        return self

    @property
    def frame_id(self):
        """
        Unique frame identifier within DHF1K.
        """

        return (
            f"{self.video_id:04d}_"
            f"{self.frame_index:06d}"
        )

    @property
    def is_first_frame(self):
        return self.frame_index == 1

    @property
    def should_reset(self):
        """
        Reset temporal state at video start or cut.
        """

        return (
            self.is_first_frame
            or self.is_scene_cut
        )

    @property
    def has_saliency(self):
        return self.saliency is not None

    @property
    def has_fixation_annotation(self):
        return self.fixation_map is not None

    @property
    def has_fixations(self):

        return (
            self.fixation_map is not None
            and bool(self.fixation_map.any())
        )

    @property
    def fixation_count(self):
        """
        Number of unique active fixation pixels.

        None indicates a missing annotation.
        Zero indicates an available but empty map.
        """

        if self.fixation_map is None:
            return None

        return int(
            np.count_nonzero(self.fixation_map)
        )


@dataclass
class PredictionSample:
    """
    Common model prediction representation.

    Shape: [1, 192, 256]
    Dtype: float32
    Range: [0, 1]
    """

    model_name: str
    video_id: int
    frame_index: int

    prediction: torch.Tensor

    inference_ms: Optional[float] = None

    def validate(self):

        require(
            isinstance(self.model_name, str)
            and bool(self.model_name.strip()),
            "Model name must be a nonempty string."
        )

        require(
            type(self.video_id) is int
            and 1 <= self.video_id <= 1000,
            "Invalid prediction video ID."
        )

        require(
            type(self.frame_index) is int
            and self.frame_index >= 1,
            "Invalid prediction frame index."
        )

        validate_tensor(
            self.prediction,
            (1, MODEL_HEIGHT, MODEL_WIDTH),
            "Saliency prediction"
        )

        if self.inference_ms is not None:

            require(
                type(self.inference_ms) in (int, float),
                "Inference latency must be numeric."
            )

            require(
                math.isfinite(self.inference_ms)
                and self.inference_ms >= 0,
                "Inference latency must be finite "
                "and nonnegative."
            )

        return self

    @property
    def frame_id(self):

        return (
            f"{self.video_id:04d}_"
            f"{self.frame_index:06d}"
        )

    def validate_against(self, frame):

        self.validate()

        require(
            isinstance(frame, FrameSample),
            "Expected a FrameSample."
        )

        require(
            self.video_id == frame.video_id,
            "Prediction and frame video IDs differ."
        )

        require(
            self.frame_index == frame.frame_index,
            "Prediction and frame indices differ."
        )

        return self


TEMPORAL_HEIGHT = 48
TEMPORAL_WIDTH = 64

TEMPORAL_SIZE = (
    TEMPORAL_HEIGHT,
    TEMPORAL_WIDTH
)


@dataclass
class TransitionSample:
    """
    Consecutive predictions from the same video.

    Optical flow uses current-to-previous direction.

    Flow shape: [2, 48, 64]
    Channel 0: horizontal displacement
    Channel 1: vertical displacement
    """

    previous: PredictionSample
    current: PredictionSample

    flow: Optional[torch.Tensor] = None

    is_scene_cut: bool = False

    flow_direction: str = "current_to_previous"

    def validate(self):

        require(
            isinstance(self.previous, PredictionSample)
            and isinstance(self.current, PredictionSample),
            "Transition requires two PredictionSamples."
        )

        self.previous.validate()
        self.current.validate()

        require(
            self.previous.model_name
            == self.current.model_name,
            "Transition predictions must belong "
            "to the same model."
        )

        require(
            self.previous.video_id
            == self.current.video_id,
            "Cross-video transitions are not allowed."
        )

        require(
            self.current.frame_index
            == self.previous.frame_index + 1,
            "Transition frames must be consecutive."
        )

        require(
            type(self.is_scene_cut) is bool,
            "Scene-cut flag must be boolean."
        )

        require(
            self.flow_direction
            == "current_to_previous",
            "Unsupported optical flow direction."
        )

        if self.flow is not None:

            validate_tensor(
                self.flow,
                (
                    2,
                    TEMPORAL_HEIGHT,
                    TEMPORAL_WIDTH
                ),
                "Optical flow",
                check_range=False
            )

        return self

    @property
    def video_id(self):

        return self.current.video_id

    @property
    def model_name(self):

        return self.current.model_name

    @property
    def transition_id(self):

        return (
            f"{self.video_id:04d}_"
            f"{self.previous.frame_index:06d}_"
            f"{self.current.frame_index:06d}"
        )

    @property
    def has_flow(self):

        return self.flow is not None

    @property
    def eligible_for_temporal_metrics(self):

        return (
            not self.is_scene_cut
            and self.has_flow
        )

    @property
    def exclusion_reason(self):

        if self.is_scene_cut:
            return "scene_cut"

        if not self.has_flow:
            return "missing_flow"

        return None
