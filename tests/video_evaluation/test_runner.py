
"""End-to-end synthetic tests for the evaluation runner."""

import unittest
from copy import deepcopy

import numpy as np
import torch

from evaluation.video.config import load_config

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample,
)

from evaluation.video.model_factory import EvaluationModel

from evaluation.video.spatial_adapter import (
    SpatialInferenceAdapter,
)

from evaluation.video.temporal_adapter import (
    TemporalInferenceAdapter,
)

from evaluation.video.runner import (
    EvaluationRun,
    run_evaluation,
)

from evaluation.video.aggregation_integration import (
    AGGREGATION_TABLE_SCHEMAS,
)


class SyntheticSpatialAdapter(SpatialInferenceAdapter):

    def __init__(self, model_name):

        self.model_name = model_name
        self.reset_count = 0
        self.predict_count = 0

    def reset(self):

        self.reset_count += 1

    def predict(self, frame):

        self.predict_count += 1

        prediction = torch.linspace(
            0.1, 0.9, 192 * 256
        ).reshape(1, 192, 256).float()

        return PredictionSample(
            model_name=self.model_name,
            video_id=frame.video_id,
            frame_index=frame.frame_index,
            prediction=prediction,
            inference_ms=1.0,
        ).validate()

    def metadata(self):

        return {
            "model_name": self.model_name,
            "model_type": "spatial",
            "stateful": False,
            "synthetic": True,
        }


class SyntheticTemporalAdapter(TemporalInferenceAdapter):

    def __init__(self, model_name):

        self.model_name = model_name
        self.reset_count = 0
        self.predict_count = 0
        self.motion_resets = 0
        self.history = 0

    def reset(self):

        self.reset_count += 1
        self.history = 0

    def predict(self, frame, motion):

        self.predict_count += 1

        motion.validate_against(frame)

        if motion.should_reset:

            self.history = 0
            self.motion_resets += 1

        self.history += 1

        prediction = torch.linspace(
            0.2, 0.8, 192 * 256
        ).reshape(1, 192, 256).float()

        prediction = (
            prediction + 0.01 * self.history
        ).clamp(0, 1)

        return PredictionSample(
            model_name=self.model_name,
            video_id=frame.video_id,
            frame_index=frame.frame_index,
            prediction=prediction,
            inference_ms=2.0,
        ).validate()

    def metadata(self):

        return {
            "model_name": self.model_name,
            "model_type": "temporal",
            "stateful": True,
            "synthetic": True,
        }


class TestEvaluationRunner(unittest.TestCase):

    def setUp(self):

        self.config = deepcopy(load_config())

        self.config["dataset"]["max_videos"] = 2

        self.config["dataset"][
            "max_frames_per_video"
        ] = 4

        self.config["dataset"]["paths"][
            "fixation_maps"
        ] = "fixation"

        self.config["metrics"]["fixation"][
            "enabled"
        ] = True

        self.config["metrics"]["fixation"][
            "sauc"
        ]["repetitions"] = 2

        self.config["metrics"]["temporal"][
            "enabled"
        ] = True

        self.config["models"]["spatial_temporal"][
            "enabled"
        ] = True

        self.config["models"]["spatial_temporal"][
            "weights"
        ] = "synthetic_temporal.pth"

        self.spatial = SyntheticSpatialAdapter(
            "spatial_salicon"
        )

        self.temporal = SyntheticTemporalAdapter(
            "spatial_temporal"
        )

        self.models = {
            "spatial_salicon": EvaluationModel(
                "spatial_salicon",
                "spatial",
                self.spatial,
            ),

            "spatial_temporal": EvaluationModel(
                "spatial_temporal",
                "temporal",
                self.temporal,
            ),
        }

        self.source_calls = 0
        self.events = []

    def frame_source(self):

        self.source_calls += 1

        target = torch.linspace(
            0, 1, 192 * 256
        ).reshape(1, 192, 256).float()

        for video_id in (41, 42):

            for index in range(1, 5):

                rgb = torch.zeros(
                    3, 192, 256
                )

                # Introduce one obvious scene cut.
                if video_id == 41 and index >= 3:

                    rgb[1] = 1.0

                else:

                    rgb[0] = 1.0

                fixation = np.zeros(
                    (192, 256),
                    dtype=np.uint8,
                )

                offset = (
                    10 if video_id == 42 else 0
                )

                fixation[60 + index, 80 + offset] = 1
                fixation[100 + index, 150 + offset] = 1

                yield FrameSample(
                    video_id=video_id,
                    frame_index=index,
                    rgb=rgb,
                    original_size=(192, 256),
                    saliency=(
                        target.clone()
                        if index != 4 else None
                    ),
                    fixation_map=(
                        fixation
                        if index != 4 else None
                    ),
                    timestamp_seconds=(
                        (index - 1) / 30
                    ),
                ).validate()

    def execute_runner(self, **kwargs):

        return run_evaluation(
            self.config,
            frame_source_factory=self.frame_source,
            models=self.models,
            progress_callback=self.events.append,
            **kwargs,
        )

    def test_complete_runner(self):

        run = self.execute_runner()

        self.assertIsInstance(run, EvaluationRun)

        self.assertIs(run.validate(), run)

        result = run.evaluation

        self.assertEqual(
            result.progress.total_frames, 8
        )

        self.assertEqual(
            result.progress.total_videos, 2
        )

        self.assertEqual(
            len(result.frame_records), 16
        )

        self.assertEqual(
            len(result.transition_records), 12
        )

        self.assertEqual(
            self.spatial.predict_count, 8
        )

        self.assertEqual(
            self.temporal.predict_count, 8
        )

        self.assertEqual(self.source_calls, 2)

    def test_scene_cut_and_video_resets(self):

        run = self.execute_runner()

        self.assertEqual(
            run.evaluation.progress.total_scene_cuts,
            1,
        )

        self.assertEqual(
            self.temporal.motion_resets, 3
        )

        cuts = [
            record
            for record in (
                run.evaluation.transition_records
            )
            if record["is_scene_cut"]
        ]

        self.assertEqual(len(cuts), 2)

        for record in cuts:

            self.assertEqual(
                record["temporal_status"],
                "skipped",
            )

        for record in run.evaluation.transition_records:

            self.assertEqual(
                record["current_frame_index"],
                record["previous_frame_index"] + 1,
            )

    def test_fixation_pool(self):

        run = self.execute_runner()

        metadata = (
            run.evaluation.fixation_pool_metadata
        )

        self.assertEqual(
            metadata["status"], "ready"
        )

        self.assertEqual(
            metadata["processed_frames"], 8
        )

        self.assertEqual(
            metadata["contributing_frames"], 6
        )

        self.assertEqual(
            metadata["total_points"], 12
        )

        valid_sauc = [
            record
            for record in run.evaluation.frame_records
            if record["sauc_status"] == "valid"
        ]

        self.assertEqual(len(valid_sauc), 12)

    def test_aggregation_schemas(self):

        run = self.execute_runner()

        tables = run.aggregation.tables()

        self.assertEqual(len(tables), 11)

        for name, columns in (
            AGGREGATION_TABLE_SCHEMAS.items()
        ):

            with self.subTest(table=name):

                self.assertEqual(
                    list(tables[name].columns),
                    list(columns),
                )

    def test_runtime_metadata(self):

        run = self.execute_runner()

        metadata = run.runtime_metadata

        self.assertEqual(
            metadata["status"], "completed"
        )

        self.assertEqual(
            metadata["processed_frames"], 8
        )

        self.assertEqual(
            metadata["frame_record_count"], 16
        )

        self.assertEqual(
            metadata["transition_record_count"], 12
        )

        self.assertEqual(
            metadata["aggregation_table_count"], 11
        )

        for field in (
            "initialization_seconds",
            "fixation_preparation_seconds",
            "evaluation_seconds",
            "aggregation_seconds",
            "total_seconds",
        ):

            self.assertGreaterEqual(
                metadata[field], 0
            )

    def test_progress_callback(self):

        self.execute_runner()

        self.assertEqual(len(self.events), 8)

        self.assertEqual(
            [
                event["processed_frames"]
                for event in self.events
            ],
            list(range(1, 9)),
        )

        self.assertEqual(
            self.events[-1]["frame_records"], 16
        )

        self.assertEqual(
            self.events[-1]["transition_records"], 12
        )

    def test_fixation_disabled(self):

        self.config["metrics"]["fixation"][
            "enabled"
        ] = False

        run = self.execute_runner()

        self.assertEqual(self.source_calls, 1)

        self.assertFalse(
            run.evaluation.fixation_pool_metadata[
                "enabled"
            ]
        )

        for record in run.evaluation.frame_records:

            self.assertEqual(
                record["sauc_status"],
                "not_requested",
            )

    def test_unsupported_recovery_rejected(self):

        self.config["metrics"]["scene_cut"][
            "enabled"
        ] = True

        with self.assertRaises(NotImplementedError):

            self.execute_runner()

        self.assertEqual(self.source_calls, 0)

    def test_incomplete_video_coverage_rejected(self):

        def incomplete_source():

            for frame in self.frame_source():

                if frame.video_id == 41:

                    yield frame

        self.config["metrics"]["fixation"][
            "enabled"
        ] = False

        with self.assertRaises(ValueError):

            run_evaluation(
                self.config,
                frame_source_factory=incomplete_source,
                models=self.models,
            )


if __name__ == "__main__":

    unittest.main()
