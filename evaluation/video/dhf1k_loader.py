"""Sequential DHF1K loading for common video evaluation."""

import math
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluation.video.config import (
    validate_config,
    resolve_project_path,
    get_video_ids,
)

from evaluation.video.contracts import (
    FrameSample,
    MODEL_HEIGHT,
    MODEL_WIDTH,
)


class DHF1KSequentialLoader:
    """Stream consecutive video frames and aligned annotations."""

    def __init__(self, config):
        validate_config(config, check_weights=False)

        dataset = config["dataset"]

        self.root = resolve_project_path(dataset["root"])
        self.paths = dict(dataset["paths"])

        self.video_ids = get_video_ids(config)

        max_videos = dataset["max_videos"]

        if max_videos is not None:
            self.video_ids = self.video_ids[:max_videos]

        self.max_frames = dataset["max_frames_per_video"]

        self.load_fixations = (
            config["metrics"]["fixation"]["enabled"]
        )

        self.height = MODEL_HEIGHT
        self.width = MODEL_WIDTH

        if not self.root.is_dir():
            raise FileNotFoundError(
                f"DHF1K root not found: {self.root}"
            )

        for video_id in self.video_ids:
            path = self.video_path(video_id)

            if not path.is_file():
                raise FileNotFoundError(
                    f"DHF1K video not found: {path}"
                )

    def video_path(self, video_id):
        return (
            self.root
            / self.paths["videos"]
            / f"{video_id:03d}.AVI"
        )

    def annotation_dir(self, video_id):
        return (
            self.root
            / self.paths["annotations"]
            / f"{video_id:04d}"
        )

    def saliency_path(self, video_id, frame_index):
        return (
            self.annotation_dir(video_id)
            / self.paths["saliency_maps"]
            / f"{frame_index:04d}.png"
        )

    def fixation_path(self, video_id, frame_index):
        directory = self.paths["fixation_maps"]

        if directory is None:
            return None

        return (
            self.annotation_dir(video_id)
            / directory
            / f"{frame_index:04d}.png"
        )

    @staticmethod
    def read_annotation(path):
        """Return None for missing files; reject corrupt files."""

        if path is None or not path.exists():
            return None

        if not path.is_file():
            raise ValueError(
                f"Invalid annotation path: {path}"
            )

        image = cv2.imread(
            str(path),
            cv2.IMREAD_UNCHANGED,
        )

        if image is None:
            raise ValueError(
                f"Unreadable annotation: {path}"
            )

        if image.ndim != 2:
            raise ValueError(
                f"Expected grayscale annotation: {path}"
            )

        if image.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 annotation: {path}"
            )

        return image

    def preprocess_rgb(self, frame):
        if (
            frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
        ):
            raise ValueError("Invalid decoded BGR frame.")

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        rgb = cv2.resize(
            rgb,
            (self.width, self.height),
            interpolation=cv2.INTER_AREA,
        )

        return (
            torch.from_numpy(rgb)
            .permute(2, 0, 1)
            .contiguous()
            .float()
            / 255.0
        )

    def preprocess_saliency(self, saliency):
        if saliency is None:
            return None

        resized = cv2.resize(
            saliency,
            (self.width, self.height),
            interpolation=cv2.INTER_AREA,
        )

        return (
            torch.from_numpy(resized)
            .unsqueeze(0)
            .float()
            / 255.0
        )

    @staticmethod
    def preprocess_fixation(fixation):
        if fixation is None:
            return None

        # Accept binary PNG encodings only.
        if not np.isin(fixation, [0, 1, 255]).all():
            raise ValueError(
                "Fixation annotation is not binary."
            )

        return (fixation > 0).astype(np.uint8)

    @staticmethod
    def get_original_size(frame, saliency, fixation):
        """Prefer original annotation resolution."""

        if saliency is not None and fixation is not None:
            if saliency.shape != fixation.shape:
                raise ValueError(
                    "Saliency and fixation resolutions differ."
                )

        if saliency is not None:
            return tuple(saliency.shape)

        if fixation is not None:
            return tuple(fixation.shape)

        return tuple(frame.shape[:2])

    def iter_video(self, video_id):
        """Yield consecutive FrameSample objects for one video."""

        if (
            type(video_id) is not int
            or video_id not in self.video_ids
        ):
            raise ValueError(
                f"Video not selected for evaluation: {video_id}"
            )

        path = self.video_path(video_id)

        capture = cv2.VideoCapture(str(path))

        decoded = 0

        try:
            if not capture.isOpened():
                raise OSError(
                    f"Unable to open video: {path}"
                )

            fps = float(
                capture.get(cv2.CAP_PROP_FPS)
            )

            if not math.isfinite(fps) or fps <= 0:
                fps = None

            reported = float(
                capture.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            expected = (
                int(reported)
                if math.isfinite(reported) and reported > 0
                else None
            )

            while (
                self.max_frames is None
                or decoded < self.max_frames
            ):
                success, frame = capture.read()

                if not success:
                    if expected is not None and decoded < expected:
                        raise OSError(
                            f"Premature decoding termination: {path}; "
                            f"decoded {decoded} of {expected} frames."
                        )

                    break

                decoded += 1

                saliency = self.read_annotation(
                    self.saliency_path(video_id, decoded)
                )

                fixation = None

                if self.load_fixations:
                    fixation = self.read_annotation(
                        self.fixation_path(video_id, decoded)
                    )

                original_size = self.get_original_size(
                    frame, saliency, fixation
                )

                sample = FrameSample(
                    video_id=video_id,
                    frame_index=decoded,
                    rgb=self.preprocess_rgb(frame),
                    original_size=original_size,
                    saliency=self.preprocess_saliency(saliency),
                    fixation_map=self.preprocess_fixation(fixation),
                    is_scene_cut=False,
                    timestamp_seconds=(
                        (decoded - 1) / fps
                        if fps is not None
                        else None
                    ),
                )

                yield sample.validate()

            if decoded == 0:
                raise OSError(
                    f"No frames decoded: {path}"
                )

        finally:
            capture.release()

    def __iter__(self):
        """Iterate through selected videos in configured order."""

        for video_id in self.video_ids:
            yield from self.iter_video(video_id)
