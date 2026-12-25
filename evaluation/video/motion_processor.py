
"""Shared sequential motion processing for video evaluation."""

import math
import time

from dataclasses import replace
from numbers import Real

import cv2
import numpy as np
import torch

from motion.optical_flow import (
    compute_flow,
    flow_to_tensor,
)

from scene_detection.histogram_cut import (
    SceneCutDetector,
)

from evaluation.video.config import validate_config

from evaluation.video.contracts import (
    FrameSample,
    MODEL_HEIGHT,
    MODEL_WIDTH,
)

from evaluation.video.motion_contracts import (
    MotionSample,
    FEATURE_FLOW_SIZE,
    EVALUATION_FLOW_SIZE,
    FLOW_DIRECTION,
)


def rgb_tensor_to_bgr_uint8(rgb):
    """Convert model-resolution RGB float32 to BGR uint8."""

    if not isinstance(rgb, torch.Tensor):
        raise TypeError("Expected a torch.Tensor.")

    if tuple(rgb.shape) != (
        3,
        MODEL_HEIGHT,
        MODEL_WIDTH,
    ):
        raise ValueError("Invalid RGB dimensions.")

    if rgb.dtype != torch.float32:
        raise ValueError("RGB must use float32.")

    if not torch.isfinite(rgb).all().item():
        raise ValueError("RGB contains nonfinite values.")

    if (
        rgb.min().item() < 0
        or rgb.max().item() > 1
    ):
        raise ValueError("RGB must be in [0, 1].")

    rgb_uint8 = (
        rgb.detach()
        .cpu()
        .permute(1, 2, 0)
        .mul(255.0)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .contiguous()
        .numpy()
    )

    bgr = cv2.cvtColor(
        rgb_uint8,
        cv2.COLOR_RGB2BGR,
    )

    return np.ascontiguousarray(bgr)


class SharedMotionProcessor:
    """Compute model-independent motion once per transition."""

    def __init__(self, scene_threshold=0.5):

        if (
            isinstance(scene_threshold, bool)
            or not isinstance(scene_threshold, Real)
            or not math.isfinite(scene_threshold)
            or not 0 < scene_threshold <= 1
        ):
            raise ValueError(
                "Invalid scene-cut threshold."
            )

        self.scene_threshold = float(scene_threshold)

        self.detector = SceneCutDetector(
            threshold=self.scene_threshold
        )

        self.reset()

    @classmethod
    def from_config(cls, config):
        """Create a processor from the evaluation protocol."""

        validate_config(
            config,
            check_weights=False,
        )

        threshold = config["motion"][
            "scene_detection"
        ]["threshold"]

        return cls(scene_threshold=threshold)

    def reset(self):
        """Clear all previous-video motion state."""

        self.previous_video_id = None
        self.previous_frame_index = None
        self.previous_bgr = None

        self.detector.reset()

        # The upstream detector retains this value
        # after reset. Clear it explicitly here.
        self.detector.last_distance = 0.0

    def _validate_sequence(self, frame):
        """Reject duplicate, missing or out-of-order frames."""

        if self.previous_video_id is None:

            if frame.frame_index != 1:
                raise ValueError(
                    "Processing must begin at frame 1."
                )

            return True

        if frame.video_id != self.previous_video_id:

            if frame.frame_index != 1:
                raise ValueError(
                    "A new video must begin at frame 1."
                )

            return True

        expected = self.previous_frame_index + 1

        if frame.frame_index != expected:
            raise ValueError(
                f"Expected frame {expected}, "
                f"received {frame.frame_index}."
            )

        return False

    @staticmethod
    def _zero_feature_flow():

        return torch.zeros(
            (2, *FEATURE_FLOW_SIZE),
            dtype=torch.float32,
        )

    @staticmethod
    def _compute_flows(current_bgr, previous_bgr):
        """Compute backward flow once and resize twice."""

        dense_flow = compute_flow(
            current_bgr,
            previous_bgr,
        )

        expected_shape = (
            MODEL_HEIGHT,
            MODEL_WIDTH,
            2,
        )

        if not isinstance(dense_flow, np.ndarray):
            raise TypeError(
                "Optical flow must be a numpy array."
            )

        if dense_flow.shape != expected_shape:
            raise ValueError(
                "Unexpected dense optical flow shape."
            )

        if dense_flow.dtype != np.float32:
            raise ValueError(
                "Dense optical flow must use float32."
            )

        if not np.isfinite(dense_flow).all():
            raise ValueError(
                "Dense optical flow contains nonfinite values."
            )

        feature_flow = flow_to_tensor(
            dense_flow,
            *FEATURE_FLOW_SIZE,
        )[0].contiguous()

        evaluation_flow = flow_to_tensor(
            dense_flow,
            *EVALUATION_FLOW_SIZE,
        )[0].contiguous()

        return feature_flow, evaluation_flow

    @torch.no_grad()
    def process(self, frame):
        """Return an updated frame and shared motion sample."""

        if not isinstance(frame, FrameSample):
            raise TypeError("Expected a FrameSample.")

        frame.validate()

        if frame.is_scene_cut:
            raise ValueError(
                "Expected a frame without preassigned scene cuts."
            )

        new_video = self._validate_sequence(frame)

        start = time.perf_counter()

        current_bgr = rgb_tensor_to_bgr_uint8(
            frame.rgb
        )

        if new_video:
            self.reset()

        previous_index = self.previous_frame_index

        # Preserve the detector state until the
        # complete motion result has been validated.
        detector_previous = self.detector.prev_frame
        detector_distance = self.detector.last_distance

        try:

            is_scene_cut = bool(
                self.detector.update(current_bgr)
            )

            if new_video:

                is_scene_cut = False
                histogram_distance = None

            else:

                histogram_distance = float(
                    self.detector.last_distance
                )

            should_reset = (
                new_video or is_scene_cut
            )

            if should_reset:

                feature_flow = self._zero_feature_flow()
                evaluation_flow = None

            else:

                feature_flow, evaluation_flow = (
                    self._compute_flows(
                        current_bgr,
                        self.previous_bgr,
                    )
                )

            motion_ms = (
                time.perf_counter() - start
            ) * 1000.0

            updated_frame = replace(
                frame,
                is_scene_cut=is_scene_cut,
            )

            motion = MotionSample(
                video_id=frame.video_id,
                frame_index=frame.frame_index,
                previous_frame_index=previous_index,
                feature_flow=feature_flow,
                evaluation_flow=evaluation_flow,
                is_scene_cut=is_scene_cut,
                should_reset=should_reset,
                histogram_distance=histogram_distance,
                flow_direction=FLOW_DIRECTION,
                motion_ms=motion_ms,
            )

            motion.validate_against(updated_frame)

        except Exception:

            self.detector.prev_frame = detector_previous
            self.detector.last_distance = detector_distance

            raise

        self.previous_video_id = frame.video_id
        self.previous_frame_index = frame.frame_index
        self.previous_bgr = current_bgr

        return updated_frame, motion

    def metadata(self):
        """Return serializable motion protocol information."""

        return {
            "optical_flow_algorithm": "farneback",
            "flow_direction": FLOW_DIRECTION,
            "flow_precision": "float32",
            "flow_device": "cpu",
            "input_resolution": [
                MODEL_HEIGHT,
                MODEL_WIDTH,
            ],
            "feature_flow_resolution": list(
                FEATURE_FLOW_SIZE
            ),
            "evaluation_flow_resolution": list(
                EVALUATION_FLOW_SIZE
            ),
            "scene_detection_algorithm": (
                "hsv_histogram_bhattacharyya"
            ),
            "scene_detection_threshold": (
                self.scene_threshold
            ),
            "scene_detection_comparison": (
                "strictly_greater_than"
            ),
            "reset_at_video_start": True,
            "reset_on_detected_cut": True,
            "compute_flow_across_cuts": False,
            "compute_flow_across_videos": False,
            "latency_scope": (
                "rgb_conversion_scene_detection_and_flow"
            ),
            "opencv_version": cv2.__version__,
            "source_commit": (
                "00a0731226231133fbdf745abf3d3ae68f36b6e1"
            ),
        }
