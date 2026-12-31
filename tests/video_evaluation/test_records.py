"""Regression tests for standardized frame records."""

import unittest
import json

from dataclasses import replace
from io import StringIO

import numpy as np
import pandas as pd
import torch

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample,
    MODEL_SIZE
)

from evaluation.video.records import (
    build_frame_record,
    FRAME_RECORD_COLUMNS
)

from evaluation.video.spatial_metrics import (
    evaluate_spatial_frame,
    SPATIAL_METRIC_NAMES
)


class TestFrameRecords(unittest.TestCase):

    def setUp(self):

        torch.manual_seed(42)

        self.target = torch.rand(1, *MODEL_SIZE)

        fixations = np.zeros(
            (480, 640), dtype=np.uint8
        )

        fixations[100, 200] = 1
        fixations[240, 320] = 1
        fixations[350, 450] = 1

        self.frame = FrameSample(
            video_id=41,
            frame_index=1,
            rgb=torch.rand(3, *MODEL_SIZE),
            original_size=(480, 640),
            saliency=self.target,
            fixation_map=fixations,
            timestamp_seconds=0.0
        )

        self.prediction = PredictionSample(
            model_name="spatial_salicon",
            video_id=41,
            frame_index=1,
            prediction=self.target.clone(),
            inference_ms=8.0
        )

    def test_complete_record(self):

        record = build_frame_record(
            self.frame, self.prediction
        )

        self.assertEqual(len(record), 20)

        self.assertEqual(
            tuple(record), FRAME_RECORD_COLUMNS
        )

        self.assertEqual(
            record["frame_id"], "0041_000001"
        )

        self.assertEqual(
            record["model_name"], "spatial_salicon"
        )

        self.assertEqual(record["video_id"], 41)
        self.assertEqual(record["frame_index"], 1)
        self.assertEqual(record["original_height"], 480)
        self.assertEqual(record["original_width"], 640)
        self.assertEqual(record["fixation_count"], 3)
        self.assertEqual(record["inference_ms"], 8.0)

        self.assertTrue(record["has_saliency"])
        self.assertTrue(record["has_fixation_annotation"])

        self.assertEqual(
            record["spatial_status"], "valid"
        )

        self.assertIsNone(
            record["spatial_exclusion_reason"]
        )

    def test_reference_equivalence(self):

        record = build_frame_record(
            self.frame, self.prediction
        )

        reference = evaluate_spatial_frame(
            self.frame, self.prediction
        )

        for metric in SPATIAL_METRIC_NAMES:

            self.assertAlmostEqual(
                record[metric],
                reference[metric],
                places=6
            )

    def test_missing_ground_truth(self):

        record = build_frame_record(
            replace(self.frame, saliency=None),
            self.prediction
        )

        self.assertEqual(
            record["saliency_quality"], "missing"
        )

        self.assertEqual(
            record["spatial_status"], "skipped"
        )

        self.assertEqual(
            record["spatial_exclusion_reason"],
            "missing_saliency"
        )

        for metric in SPATIAL_METRIC_NAMES:
            self.assertIsNone(record[metric])

    def test_degenerate_ground_truth(self):

        cases = [
            (
                torch.zeros_like(self.target),
                "all_zero",
                "empty_saliency"
            ),
            (
                torch.full_like(self.target, 0.5),
                "constant",
                "constant_saliency"
            )
        ]

        for target, quality, reason in cases:

            with self.subTest(quality=quality):

                record = build_frame_record(
                    replace(self.frame, saliency=target),
                    self.prediction
                )

                self.assertEqual(
                    record["saliency_quality"], quality
                )

                self.assertEqual(
                    record["spatial_status"], "skipped"
                )

                self.assertEqual(
                    record["spatial_exclusion_reason"],
                    reason
                )

                for metric in SPATIAL_METRIC_NAMES:
                    self.assertIsNone(record[metric])

    def test_degenerate_predictions_retained(self):

        cases = [
            (
                torch.zeros_like(self.target),
                "all_zero"
            ),
            (
                torch.full_like(self.target, 0.5),
                "constant"
            )
        ]

        for tensor, quality in cases:

            with self.subTest(quality=quality):

                record = build_frame_record(
                    self.frame,
                    replace(
                        self.prediction,
                        prediction=tensor
                    )
                )

                self.assertEqual(
                    record["prediction_quality"],
                    quality
                )

                self.assertEqual(
                    record["spatial_status"], "valid"
                )

                self.assertIsNone(
                    record["spatial_exclusion_reason"]
                )

                self.assertAlmostEqual(
                    record["cc"], 0.0, places=5
                )

                for metric in SPATIAL_METRIC_NAMES:
                    self.assertIsInstance(
                        record[metric], float
                    )

    def test_missing_fixations(self):

        record = build_frame_record(
            replace(self.frame, fixation_map=None),
            self.prediction
        )

        self.assertFalse(
            record["has_fixation_annotation"]
        )

        self.assertIsNone(record["fixation_count"])

        self.assertEqual(
            record["spatial_status"], "valid"
        )

    def test_empty_fixations(self):

        record = build_frame_record(
            replace(
                self.frame,
                fixation_map=np.zeros(
                    (480, 640), dtype=np.uint8
                )
            ),
            self.prediction
        )

        self.assertTrue(
            record["has_fixation_annotation"]
        )

        self.assertEqual(record["fixation_count"], 0)

        self.assertEqual(
            record["spatial_status"], "valid"
        )

    def test_metric_subset(self):

        record = build_frame_record(
            self.frame,
            self.prediction,
            metric_names=["cc", "sim"]
        )

        self.assertIsNotNone(record["cc"])
        self.assertIsNotNone(record["sim"])
        self.assertIsNone(record["kl"])
        self.assertIsNone(record["mse"])

        self.assertEqual(
            tuple(record), FRAME_RECORD_COLUMNS
        )

    def test_scene_cut_spatial_eligibility(self):

        record = build_frame_record(
            replace(self.frame, is_scene_cut=True),
            self.prediction
        )

        self.assertTrue(record["is_scene_cut"])

        self.assertEqual(
            record["spatial_status"], "valid"
        )

    def test_optional_metadata(self):

        record = build_frame_record(
            replace(
                self.frame,
                timestamp_seconds=None
            ),
            replace(
                self.prediction,
                inference_ms=None
            )
        )

        self.assertIsNone(
            record["timestamp_seconds"]
        )

        self.assertIsNone(record["inference_ms"])

    def test_json_serialization(self):

        for target in [
            self.target,
            None,
            torch.zeros_like(self.target)
        ]:

            record = build_frame_record(
                replace(self.frame, saliency=target),
                self.prediction
            )

            serialized = json.dumps(
                record, allow_nan=False
            )

            self.assertEqual(
                json.loads(serialized), record
            )

    def test_csv_round_trip(self):

        records = [
            build_frame_record(
                self.frame, self.prediction
            ),

            build_frame_record(
                replace(self.frame, frame_index=2),
                replace(
                    self.prediction,
                    frame_index=2,
                    prediction=torch.zeros_like(self.target)
                )
            ),

            build_frame_record(
                replace(
                    self.frame,
                    frame_index=3,
                    saliency=None
                ),
                replace(
                    self.prediction,
                    frame_index=3
                )
            )
        ]

        df = pd.DataFrame(
            records,
            columns=FRAME_RECORD_COLUMNS
        )

        self.assertEqual(df.shape, (3, 20))

        restored = pd.read_csv(
            StringIO(df.to_csv(index=False)),
            dtype={"frame_id": "string"}
        )

        self.assertEqual(restored.shape, (3, 20))

        self.assertEqual(
            restored["frame_id"].tolist(),
            [
                "0041_000001",
                "0041_000002",
                "0041_000003"
            ]
        )

        self.assertAlmostEqual(
            restored.loc[1, "cc"], 0.0, places=5
        )

        self.assertTrue(
            pd.isna(restored.loc[2, "cc"])
        )

        self.assertEqual(
            restored["cc"].count(), 2
        )

        self.assertEqual(
            restored["cc"].isna().sum(), 1
        )

        self.assertEqual(
            restored["prediction_quality"].tolist(),
            df["prediction_quality"].tolist()
        )

    def test_invalid_alignment(self):

        for changes in [
            {"video_id": 42},
            {"frame_index": 2}
        ]:

            with self.subTest(changes=changes):

                with self.assertRaises(ValueError):

                    build_frame_record(
                        self.frame,
                        replace(self.prediction, **changes)
                    )

    def test_invalid_prediction_with_missing_target(self):

        with self.assertRaises(ValueError):

            build_frame_record(
                replace(self.frame, saliency=None),
                replace(
                    self.prediction,
                    prediction=torch.full_like(
                        self.target, float("nan")
                    )
                )
            )

    def test_invalid_metric_selection(self):

        with self.assertRaises(ValueError):

            build_frame_record(
                self.frame,
                self.prediction,
                metric_names=["unknown"]
            )

    def test_invalid_input_types(self):

        for frame, prediction in [
            (None, self.prediction),
            (self.frame, None)
        ]:

            with self.assertRaises(ValueError):

                build_frame_record(
                    frame, prediction
                )


if __name__ == "__main__":
    unittest.main()
