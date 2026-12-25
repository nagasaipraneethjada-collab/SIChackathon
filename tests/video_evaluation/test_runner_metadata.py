
"""Regression tests for evaluation identity and metadata validation."""

import unittest
from copy import deepcopy
from dataclasses import replace

import numpy as np
import torch

from evaluation.video.config import load_config
from evaluation.video.contracts import (
    FrameSample,
    PredictionSample,
    TransitionSample,
)
from evaluation.video.runner_contracts import (
    RunnerSettings,
    RunnerProgress,
    EvaluationResult,
)
from evaluation.video.records import (
    build_unified_frame_record,
)
from evaluation.video.transition_records import (
    build_transition_record,
)
from evaluation.video.metadata_validation import (
    validate_timestamp,
)


class TestRunnerMetadata(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.settings = replace(
            RunnerSettings.from_config(load_config()),
            model_names=("reference", "candidate"),
            video_ids=(41, 42),
            spatial_metric_names=("cc", "sim", "kl", "mse"),
            fixation_metric_names=("nss", "fixation_auc"),
            temporal_metric_names=(
                "raw_mc_error",
                "normalized_mc_error",
            ),
            scene_cut_recovery_enabled=False,
            max_frames_per_video=None,
        )

        cls.target = torch.linspace(
            0, 1, 192 * 256
        ).reshape(1, 192, 256).float()

        cls.rgb = torch.zeros(3, 192, 256)
        cls.flow = torch.zeros(2, 48, 64)

        cls.fixations = np.zeros(
            (192, 256), dtype=np.uint8
        )

        cls.fixations[80, 100] = 1
        cls.fixations[100, 150] = 1

        cls.result = cls.create_result(cls.settings)

    @classmethod
    def create_result(
        cls,
        settings,
        frame_count=4,
        missing_timestamps=False,
    ):

        progress = RunnerProgress(settings)

        frames = []
        transitions = []

        for video_id in settings.video_ids:

            previous_frame = None
            previous_predictions = {}

            for index in range(1, frame_count + 1):

                cut = video_id == 41 and index == 3

                frame = FrameSample(
                    video_id=video_id,
                    frame_index=index,
                    rgb=cls.rgb,
                    original_size=(192, 256),
                    saliency=(
                        cls.target if index != 4 else None
                    ),
                    fixation_map=(
                        cls.fixations.copy()
                        if index != 4 else None
                    ),
                    is_scene_cut=cut,
                    timestamp_seconds=(
                        None if missing_timestamps
                        else (index - 1) / 30
                    ),
                ).validate()

                progress.observe(frame)

                predictions = {}

                for name in settings.model_names:

                    pred = PredictionSample(
                        model_name=name,
                        video_id=video_id,
                        frame_index=index,
                        prediction=(
                            cls.target.clone()
                            if name == "reference"
                            else 0.5 + (
                                0.2 if index % 2 else -0.2
                            ) * (cls.target - 0.5)
                        ),
                        inference_ms=(
                            10.0 if name == "reference"
                            else 20.0
                        ),
                    ).validate()

                    predictions[name] = pred

                    frames.append(
                        build_unified_frame_record(
                            frame,
                            pred,
                            spatial_metric_names=(
                                settings.spatial_metric_names
                            ),
                            fixation_metric_names=(
                                settings.fixation_metric_names
                            ),
                        )
                    )

                    if (
                        settings.temporal_enabled
                        and previous_frame is not None
                    ):

                        transition = TransitionSample(
                            previous=previous_predictions[name],
                            current=pred,
                            flow=None if cut else cls.flow,
                            is_scene_cut=cut,
                        ).validate()

                        transitions.append(
                            build_transition_record(
                                transition,
                                previous_frame,
                                frame,
                                occ_thr=(
                                    settings.photometric_threshold
                                ),
                                epsilon=(
                                    settings.normalization_epsilon
                                ),
                                min_valid_pixels=(
                                    settings.min_valid_pixels
                                ),
                            )
                        )

                previous_frame = frame
                previous_predictions = predictions

        return EvaluationResult(
            settings=settings,
            progress=progress,
            frame_records=frames,
            transition_records=transitions,
            model_metadata={
                name: {} for name in settings.model_names
            },
        )

    def mutate(
        self,
        collection,
        changes,
        frame_index=2,
        model_name="candidate",
        both_models=False,
    ):

        records = deepcopy(
            getattr(self.result, collection)
        )

        index_key = (
            "frame_index"
            if collection == "frame_records"
            else "current_frame_index"
        )

        for record in records:

            if (
                record["video_id"] == 41
                and record[index_key] == frame_index
                and (
                    both_models
                    or record["model_name"] == model_name
                )
            ):

                record.update(changes)

        return replace(
            self.result,
            **{collection: records},
        )

    def test_complete_multi_transition_result(self):

        self.assertIs(
            self.result.validate_complete(),
            self.result,
        )

        self.assertEqual(
            len(self.result.frame_records), 16
        )

        self.assertEqual(
            len(self.result.transition_records), 12
        )

    def test_shared_frame_metadata(self):

        changes = {
            "timestamp_seconds": 0.25,
            "original_height": 480,
            "original_width": 640,
            "is_scene_cut": True,
            "has_saliency": False,
            "fixation_count": 3,
            "saliency_quality": "constant",
            "fixation_quality": "empty",
        }

        for field, value in changes.items():

            with self.subTest(field=field):

                invalid = self.mutate(
                    "frame_records",
                    {field: value},
                )

                with self.assertRaisesRegex(
                    ValueError,
                    "Shared frame metadata mismatch",
                ):
                    invalid.validate_complete()

    def test_fixation_availability_mismatch(self):

        invalid = self.mutate(
            "frame_records",
            {
                "has_fixation_annotation": False,
                "fixation_count": None,
            },
        )

        with self.assertRaisesRegex(
            ValueError,
            "Shared frame metadata mismatch",
        ):
            invalid.validate_complete()

    def test_shared_transition_metadata(self):

        changes = {
            "has_flow": False,
            "temporal_status": "skipped",
            "temporal_exclusion_reason": "missing_flow",
            "total_pixels": 100,
            "in_bounds_pixels": 100,
            "valid_pixels": 100,
            "valid_pixel_fraction": 0.5,
        }

        for field, value in changes.items():

            with self.subTest(field=field):

                invalid = self.mutate(
                    "transition_records",
                    {field: value},
                )

                with self.assertRaisesRegex(
                    ValueError,
                    "Shared transition metadata mismatch",
                ):
                    invalid.validate_complete()

    def test_formatted_identifiers(self):

        cases = (
            ("frame_records", "frame_id"),
            ("transition_records", "transition_id"),
        )

        for collection, field in cases:

            with self.subTest(field=field):

                invalid = self.mutate(
                    collection,
                    {field: "incorrect"},
                )

                with self.assertRaisesRegex(
                    ValueError,
                    "Invalid formatted",
                ):
                    invalid.validate_complete()

    def test_invalid_frame_metadata(self):

        cases = (
            ("original_height", 0),
            ("original_width", -1),
            ("original_height", 192.0),
            ("is_scene_cut", 1),
            ("has_saliency", 1),
            ("has_fixation_annotation", 1),
            ("fixation_count", -1),
            ("fixation_count", 192 * 256 + 1),
            ("fixation_count", 2.0),
            ("fixation_count", True),
            ("fixation_count", None),
        )

        for field, value in cases:

            with self.subTest(field=field, value=value):

                invalid = self.mutate(
                    "frame_records",
                    {field: value},
                )

                with self.assertRaises(ValueError):
                    invalid.validate_complete()

    def test_unexpected_fixation_count(self):

        invalid = self.mutate(
            "frame_records",
            {"has_fixation_annotation": False},
        )

        with self.assertRaisesRegex(
            ValueError,
            "Unexpected fixation count",
        ):
            invalid.validate_complete()

    def test_timestamp_values(self):

        for value in (None, 0, 0.0, 1.25):

            with self.subTest(valid=value):
                validate_timestamp(value)

        for value in (
            -1,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            "0.5",
        ):

            with self.subTest(invalid=value):

                with self.assertRaises(ValueError):
                    validate_timestamp(value)

    def test_decreasing_timestamps(self):

        invalid = self.mutate(
            "frame_records",
            {"timestamp_seconds": 1.0},
            both_models=True,
        )

        with self.assertRaisesRegex(
            ValueError,
            "nondecreasing within a video",
        ):
            invalid.validate_complete()

    def test_transition_timestamp_alignment(self):

        for field in (
            "previous_timestamp_seconds",
            "current_timestamp_seconds",
        ):

            with self.subTest(field=field):

                invalid = self.mutate(
                    "transition_records",
                    {field: 0.5},
                )

                with self.assertRaisesRegex(
                    ValueError,
                    "frame timestamp mismatch",
                ):
                    invalid.validate_complete()

    def test_first_frame_scene_cut(self):

        invalid = self.mutate(
            "frame_records",
            {"is_scene_cut": True},
            frame_index=1,
        )

        with self.assertRaisesRegex(
            ValueError,
            "First frame cannot be a scene cut",
        ):
            invalid.validate_complete()

    def test_scene_cut_count(self):

        invalid = self.mutate(
            "frame_records",
            {"is_scene_cut": False},
            frame_index=3,
            both_models=True,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Scene-cut count mismatch",
        ):
            invalid.validate_complete()

    def test_transition_scene_cut_alignment(self):

        invalid = self.mutate(
            "transition_records",
            {"is_scene_cut": False},
            frame_index=3,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Transition scene-cut mismatch",
        ):
            invalid.validate_complete()

    def test_flow_direction(self):

        invalid = self.mutate(
            "transition_records",
            {"flow_direction": "previous_to_current"},
        )

        with self.assertRaisesRegex(
            ValueError,
            "Invalid transition flow direction",
        ):
            invalid.validate_complete()

    def test_invalid_transition_booleans(self):

        for field in ("is_scene_cut", "has_flow"):

            with self.subTest(field=field):

                invalid = self.mutate(
                    "transition_records",
                    {field: 1},
                )

                with self.assertRaisesRegex(
                    ValueError,
                    "Invalid transition boolean metadata",
                ):
                    invalid.validate_complete()

    def test_model_specific_independence(self):

        modified = self.mutate(
            "frame_records",
            {
                "prediction_quality": "constant",
                "inference_ms": 50.0,
                "cc": 0.0,
            },
        )

        self.assertIs(
            modified.validate_complete(),
            modified,
        )

        modified = self.mutate(
            "transition_records",
            {"raw_mc_error": 0.25},
        )

        self.assertIs(
            modified.validate_complete(),
            modified,
        )

    def test_missing_annotations(self):

        missing = [
            record
            for record in self.result.frame_records
            if record["frame_index"] == 4
        ]

        self.assertEqual(len(missing), 4)

        for record in missing:

            self.assertFalse(record["has_saliency"])
            self.assertFalse(
                record["has_fixation_annotation"]
            )
            self.assertIsNone(record["fixation_count"])
            self.assertEqual(
                record["spatial_status"], "skipped"
            )
            self.assertEqual(
                record["nss_status"], "skipped"
            )
            self.assertEqual(
                record["fixation_auc_status"], "skipped"
            )

    def test_missing_timestamps(self):

        result = self.create_result(
            self.settings,
            missing_timestamps=True,
        )

        self.assertIs(
            result.validate_complete(), result
        )

    def test_temporal_disabled(self):

        settings = replace(
            self.settings,
            temporal_metric_names=(),
        )

        result = self.create_result(settings)

        self.assertIs(
            result.validate_complete(), result
        )

        self.assertEqual(
            result.transition_records, []
        )

    def test_zero_transition_videos(self):

        result = self.create_result(
            self.settings,
            frame_count=1,
        )

        self.assertIs(
            result.validate_complete(), result
        )

        self.assertEqual(
            result.transition_records, []
        )

    def test_record_order_independence(self):

        result = replace(
            self.result,
            frame_records=list(
                reversed(self.result.frame_records)
            ),
            transition_records=list(
                reversed(self.result.transition_records)
            ),
        )

        self.assertIs(
            result.validate_complete(), result
        )

    def test_reproducibility(self):

        frames = deepcopy(self.result.frame_records)

        transitions = deepcopy(
            self.result.transition_records
        )

        progress = deepcopy(
            self.result.progress.metadata()
        )

        self.result.validate_complete()
        self.result.validate_complete()

        self.assertEqual(
            self.result.frame_records, frames
        )

        self.assertEqual(
            self.result.transition_records,
            transitions,
        )

        self.assertEqual(
            self.result.progress.metadata(),
            progress,
        )

    def test_duplicate_transition_identity(self):

        records = deepcopy(
            self.result.transition_records
        )

        records[-1] = deepcopy(records[0])

        invalid = replace(
            self.result,
            transition_records=records,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate transition record",
        ):
            invalid.validate_complete()

    def test_transition_identity_coverage(self):

        records = deepcopy(
            self.result.transition_records
        )

        records[-1]["previous_frame_index"] = 4
        records[-1]["current_frame_index"] = 5

        invalid = replace(
            self.result,
            transition_records=records,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Transition identity coverage mismatch",
        ):
            invalid.validate_complete()


if __name__ == "__main__":
    unittest.main()
