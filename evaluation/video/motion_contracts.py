
"""Shared motion data contract for sequential video evaluation."""

import math

from dataclasses import dataclass
from numbers import Real
from typing import Optional

import torch

from evaluation.video.contracts import (
    FrameSample,
    validate_tensor,
)


FEATURE_FLOW_SIZE = (6, 8)

EVALUATION_FLOW_SIZE = (48, 64)

FLOW_DIRECTION = "current_to_previous"


@dataclass
class MotionSample:
    """Model-independent motion information for one video frame."""

    video_id: int

    frame_index: int

    previous_frame_index: Optional[int]

    feature_flow: torch.Tensor

    evaluation_flow: Optional[torch.Tensor]

    is_scene_cut: bool

    should_reset: bool

    histogram_distance: Optional[float]

    flow_direction: str = FLOW_DIRECTION

    motion_ms: Optional[float] = None

    @property
    def frame_id(self):
        return (
            f"{self.video_id:04d}_"
            f"{self.frame_index:06d}"
        )

    @property
    def is_first_frame(self):
        return self.frame_index == 1

    @property
    def has_previous_frame(self):
        return self.previous_frame_index is not None

    @property
    def has_evaluation_flow(self):
        return self.evaluation_flow is not None

    @property
    def eligible_for_temporal_metrics(self):
        return (
            self.has_previous_frame
            and not self.is_scene_cut
            and self.has_evaluation_flow
        )

    @property
    def exclusion_reason(self):
        if self.is_first_frame:
            return "first_frame"

        if self.is_scene_cut:
            return "scene_cut"

        if not self.has_evaluation_flow:
            return "missing_flow"

        return None

    def validate(self):
        """Validate motion shapes, identities and reset semantics."""

        if (
            type(self.video_id) is not int
            or not 1 <= self.video_id <= 1000
        ):
            raise ValueError("Invalid video_id.")

        if (
            type(self.frame_index) is not int
            or self.frame_index < 1
        ):
            raise ValueError("Invalid frame_index.")

        if type(self.is_scene_cut) is not bool:
            raise ValueError(
                "is_scene_cut must be boolean."
            )

        if type(self.should_reset) is not bool:
            raise ValueError(
                "should_reset must be boolean."
            )

        if self.flow_direction != FLOW_DIRECTION:
            raise ValueError(
                "Flow must use current-to-previous direction."
            )

        validate_tensor(
            self.feature_flow,
            (2, *FEATURE_FLOW_SIZE),
            "feature_flow",
            check_range=False,
        )

        if self.feature_flow.device.type != "cpu":
            raise ValueError(
                "Feature flow must be on CPU."
            )

        if self.evaluation_flow is not None:

            validate_tensor(
                self.evaluation_flow,
                (2, *EVALUATION_FLOW_SIZE),
                "evaluation_flow",
                check_range=False,
            )

            if self.evaluation_flow.device.type != "cpu":
                raise ValueError(
                    "Evaluation flow must be on CPU."
                )

        if self.histogram_distance is not None:

            distance = self.histogram_distance

            if (
                isinstance(distance, bool)
                or not isinstance(distance, Real)
                or not math.isfinite(distance)
                or not 0 <= distance <= 1
            ):
                raise ValueError(
                    "Invalid histogram distance."
                )

        if self.motion_ms is not None:

            latency = self.motion_ms

            if (
                isinstance(latency, bool)
                or not isinstance(latency, Real)
                or not math.isfinite(latency)
                or latency < 0
            ):
                raise ValueError(
                    "Invalid motion latency."
                )

        if self.is_first_frame:

            if self.previous_frame_index is not None:
                raise ValueError(
                    "First frame cannot have a previous frame."
                )

            if self.is_scene_cut:
                raise ValueError(
                    "First frame is not an internal scene cut."
                )

            if self.histogram_distance is not None:
                raise ValueError(
                    "First frame cannot have histogram distance."
                )

        else:

            if (
                type(self.previous_frame_index) is not int
                or self.previous_frame_index
                != self.frame_index - 1
            ):
                raise ValueError(
                    "Motion requires consecutive frames."
                )

            if self.histogram_distance is None:
                raise ValueError(
                    "Transition requires histogram distance."
                )

        expected_reset = (
            self.is_first_frame or self.is_scene_cut
        )

        if self.should_reset != expected_reset:
            raise ValueError(
                "Reset flag is inconsistent with frame state."
            )

        if self.should_reset:

            if torch.count_nonzero(
                self.feature_flow
            ).item() != 0:
                raise ValueError(
                    "Reset frames require zero feature flow."
                )

            if self.evaluation_flow is not None:
                raise ValueError(
                    "Reset frames cannot have evaluation flow."
                )

        elif self.evaluation_flow is None:

            raise ValueError(
                "Normal transitions require evaluation flow."
            )

        return self

    def validate_against(self, frame):
        """Validate correspondence with a FrameSample."""

        self.validate()

        if not isinstance(frame, FrameSample):
            raise TypeError("Expected a FrameSample.")

        frame.validate()

        if (
            self.video_id != frame.video_id
            or self.frame_index != frame.frame_index
        ):
            raise ValueError(
                "Motion and frame identities do not match."
            )

        if self.is_scene_cut != frame.is_scene_cut:
            raise ValueError(
                "Motion and frame scene-cut flags do not match."
            )

        if self.should_reset != frame.should_reset:
            raise ValueError(
                "Motion and frame reset flags do not match."
            )

        return self
