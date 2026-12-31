import io
import json
import unittest

import numpy as np
import pandas as pd
import torch

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample,
    MODEL_SIZE,
)

from evaluation.video.records import (
    FRAME_RECORD_COLUMNS,
    FIXATION_RECORD_COLUMNS,
    UNIFIED_FRAME_RECORD_COLUMNS,
    build_frame_record,
    build_unified_frame_record,
)

from evaluation.video.spatial_metrics import (
    evaluate_spatial_frame,
)

from evaluation.video.fixation_metrics import (
    evaluate_fixation_frame,
)

from evaluation.video.fixation_pool import (
    VideoFixationPool,
)

from evaluation.video.shuffled_auc import (
    evaluate_sauc_frame,
)


SPATIAL_NAMES = (
    "cc", "sim", "kl", "mse"
)

FIXATION_NAMES = (
    "nss", "fixation_auc", "sauc"
)

ALL_METRICS = SPATIAL_NAMES + FIXATION_NAMES


class TestUnifiedFrameRecords(unittest.TestCase):

    def setUp(self):

        self.rgb = torch.zeros(
            (3, *MODEL_SIZE),
            dtype=torch.float32,
        )

        self.target = torch.zeros(
            (1, *MODEL_SIZE),
            dtype=torch.float32,
        )

        self.target[:, 40:100, 50:120] = 1.0

        self.fixation = np.zeros(
            MODEL_SIZE,
            dtype=np.uint8,
        )

        self.fixation[60, 80] = 1
        self.fixation[70, 90] = 1

        self.other_fixation = np.zeros(
            MODEL_SIZE,
            dtype=np.uint8,
        )

        self.other_fixation[130, 180] = 1
        self.other_fixation[140, 190] = 1

        self.uniform = torch.full(
            (1, *MODEL_SIZE),
            0.5,
            dtype=torch.float32,
        )

        self.frame = self.make_frame()

        self.reference_frame = self.make_frame(
            video_id=2,
            fixation=self.other_fixation,
        )

        self.pool = self.make_pool([
            self.frame,
            self.reference_frame,
        ])

    def make_frame(
        self,
        video_id=1,
        frame_index=1,
        fixation=None,
        missing_fixation=False,
        missing_saliency=False,
        saliency=None,
        is_scene_cut=False,
        timestamp_seconds=None,
    ):

        if fixation is None:
            fixation = self.fixation

        if saliency is None:
            saliency = self.target

        return FrameSample(
            video_id=video_id,
            frame_index=frame_index,
            rgb=self.rgb.clone(),
            original_size=MODEL_SIZE,
            saliency=(
                None
                if missing_saliency
                else saliency.clone()
            ),
            fixation_map=(
                None
                if missing_fixation
                else fixation.copy()
            ),
            is_scene_cut=is_scene_cut,
            timestamp_seconds=timestamp_seconds,
        )

    def make_prediction(
        self,
        frame=None,
        prediction=None,
        model_name="unified_test",
        inference_ms=None,
    ):

        if frame is None:
            frame = self.frame

        if prediction is None:
            prediction = self.target

        return PredictionSample(
            model_name=model_name,
            video_id=frame.video_id,
            frame_index=frame.frame_index,
            prediction=prediction.clone(),
            inference_ms=inference_ms,
        )

    def make_pool(self, frames):

        pool = VideoFixationPool()

        for frame in frames:
            pool.add_frame(frame)

        pool.finalize()

        return pool

    def build(
        self,
        frame=None,
        prediction=None,
        fixation_names=FIXATION_NAMES,
        pool=None,
        spatial_names=SPATIAL_NAMES,
        repetitions=10,
        seed=42,
    ):

        if frame is None:
            frame = self.frame

        if prediction is None:
            prediction = self.make_prediction(
                frame=frame
            )

        if pool is None:
            pool = self.pool

        return build_unified_frame_record(
            frame,
            prediction,
            spatial_metric_names=spatial_names,
            fixation_metric_names=fixation_names,
            fixation_pool=pool,
            sauc_repetitions=repetitions,
            sauc_seed=seed,
        )

    def assert_all_valid(self, record):

        self.assertEqual(
            record["spatial_status"], "valid"
        )

        for metric in FIXATION_NAMES:

            self.assertEqual(
                record[f"{metric}_status"],
                "valid",
            )

            self.assertIsNone(
                record[f"{metric}_exclusion_reason"]
            )

        for metric in ALL_METRICS:

            self.assertIsInstance(
                record[metric], float
            )

            self.assertTrue(
                np.isfinite(record[metric])
            )

    def test_schema_structure(self):

        self.assertEqual(
            len(FRAME_RECORD_COLUMNS), 20
        )

        self.assertEqual(
            len(FIXATION_RECORD_COLUMNS), 11
        )

        self.assertEqual(
            len(UNIFIED_FRAME_RECORD_COLUMNS),
            31,
        )

        self.assertEqual(
            len(set(UNIFIED_FRAME_RECORD_COLUMNS)),
            31,
        )

        self.assertEqual(
            tuple(UNIFIED_FRAME_RECORD_COLUMNS),
            tuple(FRAME_RECORD_COLUMNS)
            + tuple(FIXATION_RECORD_COLUMNS),
        )

        for metric in ALL_METRICS:

            self.assertIn(
                metric,
                UNIFIED_FRAME_RECORD_COLUMNS,
            )

    def test_complete_record(self):

        record = self.build()

        self.assertEqual(
            tuple(record),
            tuple(UNIFIED_FRAME_RECORD_COLUMNS),
        )

        self.assert_all_valid(record)

        self.assertEqual(
            record["fixation_quality"], "valid"
        )

        self.assertEqual(
            record["sauc_repetitions"], 10
        )

        self.assertAlmostEqual(
            record["cc"], 1.0, places=6
        )

        self.assertAlmostEqual(
            record["sim"], 1.0, places=6
        )

        self.assertAlmostEqual(
            record["kl"], 0.0, places=6
        )

        self.assertAlmostEqual(
            record["mse"], 0.0, places=6
        )

    def test_original_spatial_compatibility(self):

        prediction = self.make_prediction()

        original = build_frame_record(
            self.frame,
            prediction,
        )

        unified = self.build(
            prediction=prediction
        )

        extracted = {
            name: unified[name]
            for name in FRAME_RECORD_COLUMNS
        }

        self.assertEqual(
            original, extracted
        )

    def test_reference_metric_equivalence(self):

        generator = torch.Generator()

        generator.manual_seed(42)

        prediction = self.make_prediction(
            prediction=torch.rand(
                (1, *MODEL_SIZE),
                generator=generator,
            )
        )

        unified = self.build(
            prediction=prediction
        )

        spatial = evaluate_spatial_frame(
            self.frame, prediction
        )

        fixation = evaluate_fixation_frame(
            self.frame, prediction
        )

        sauc = evaluate_sauc_frame(
            self.frame,
            prediction,
            self.pool,
            repetitions=10,
            seed=42,
        )

        for reference in [
            spatial, fixation, sauc
        ]:

            for name, expected in reference.items():

                if isinstance(expected, float):

                    self.assertAlmostEqual(
                        unified[name],
                        expected,
                        places=12,
                    )

                else:

                    self.assertEqual(
                        unified[name],
                        expected,
                    )

    def test_default_fixation_disabled(self):

        record = build_unified_frame_record(
            self.frame,
            self.make_prediction(),
        )

        self.assertEqual(
            record["spatial_status"], "valid"
        )

        self.assertEqual(
            record["fixation_quality"], "valid"
        )

        for metric in FIXATION_NAMES:

            self.assertIsNone(record[metric])

            self.assertEqual(
                record[f"{metric}_status"],
                "not_requested",
            )

            self.assertIsNone(
                record[f"{metric}_exclusion_reason"]
            )

        self.assertEqual(
            record["sauc_repetitions"], 0
        )

    def test_fixation_metric_subsets(self):

        for requested in [
            ("nss",),
            ("fixation_auc",),
            ("sauc",),
            ("nss", "fixation_auc"),
        ]:

            with self.subTest(requested=requested):

                record = self.build(
                    fixation_names=requested
                )

                for metric in FIXATION_NAMES:

                    if metric in requested:

                        self.assertEqual(
                            record[f"{metric}_status"],
                            "valid",
                        )

                        self.assertIsNotNone(
                            record[metric]
                        )

                    else:

                        self.assertEqual(
                            record[f"{metric}_status"],
                            "not_requested",
                        )

                        self.assertIsNone(
                            record[metric]
                        )

    def test_spatial_metric_subset(self):

        record = self.build(
            spatial_names=("cc", "mse")
        )

        self.assertIsNotNone(record["cc"])

        self.assertIsNotNone(record["mse"])

        self.assertIsNone(record["sim"])

        self.assertIsNone(record["kl"])

        for metric in FIXATION_NAMES:

            self.assertEqual(
                record[f"{metric}_status"],
                "valid",
            )

    def test_standard_fixation_without_pool(self):

        record = build_unified_frame_record(
            self.frame,
            self.make_prediction(),
            fixation_metric_names=(
                "nss", "fixation_auc"
            ),
        )

        self.assertEqual(
            record["nss_status"], "valid"
        )

        self.assertEqual(
            record["fixation_auc_status"],
            "valid",
        )

        self.assertEqual(
            record["sauc_status"],
            "not_requested",
        )

    def test_missing_saliency(self):

        frame = self.make_frame(
            missing_saliency=True
        )

        record = self.build(frame=frame)

        self.assertEqual(
            record["spatial_status"], "skipped"
        )

        self.assertEqual(
            record["spatial_exclusion_reason"],
            "missing_saliency",
        )

        for metric in SPATIAL_NAMES:

            self.assertIsNone(record[metric])

        for metric in FIXATION_NAMES:

            self.assertEqual(
                record[f"{metric}_status"],
                "valid",
            )

    def test_missing_fixation_annotation(self):

        frame = self.make_frame(
            missing_fixation=True
        )

        record = self.build(frame=frame)

        self.assertEqual(
            record["spatial_status"], "valid"
        )

        self.assertEqual(
            record["fixation_quality"], "missing"
        )

        self.assertIsNone(
            record["fixation_count"]
        )

        for metric in FIXATION_NAMES:

            self.assertIsNone(record[metric])

            self.assertEqual(
                record[f"{metric}_status"],
                "skipped",
            )

            self.assertEqual(
                record[f"{metric}_exclusion_reason"],
                "missing_fixation_annotation",
            )

    def test_both_annotations_missing(self):

        frame = self.make_frame(
            missing_saliency=True,
            missing_fixation=True,
        )

        record = self.build(frame=frame)

        self.assertEqual(
            record["spatial_status"], "skipped"
        )

        for metric in ALL_METRICS:

            self.assertIsNone(record[metric])

        for metric in FIXATION_NAMES:

            self.assertEqual(
                record[f"{metric}_status"],
                "skipped",
            )

    def test_empty_fixation_annotation(self):

        frame = self.make_frame(
            fixation=np.zeros_like(
                self.fixation
            )
        )

        record = self.build(frame=frame)

        self.assertEqual(
            record["fixation_quality"], "empty"
        )

        self.assertEqual(
            record["fixation_count"], 0
        )

        self.assertEqual(
            record["spatial_status"], "valid"
        )

        for metric in FIXATION_NAMES:

            self.assertIsNone(record[metric])

            self.assertEqual(
                record[f"{metric}_exclusion_reason"],
                "empty_fixation_map",
            )

    def test_all_positive_fixation_annotation(self):

        frame = self.make_frame(
            fixation=np.ones_like(
                self.fixation
            )
        )

        record = self.build(frame=frame)

        self.assertEqual(
            record["fixation_quality"],
            "all_positive",
        )

        self.assertEqual(
            record["nss_status"], "valid"
        )

        self.assertAlmostEqual(
            record["nss"], 0.0, places=6
        )

        for metric in (
            "fixation_auc", "sauc"
        ):

            self.assertIsNone(record[metric])

            self.assertEqual(
                record[f"{metric}_status"],
                "skipped",
            )

            self.assertEqual(
                record[f"{metric}_exclusion_reason"],
                "no_nonfixation_pixels",
            )

    def test_degenerate_saliency_annotations(self):

        cases = [
            (
                torch.zeros_like(self.target),
                "empty_saliency",
            ),
            (
                torch.full_like(self.target, 0.5),
                "constant_saliency",
            ),
        ]

        for target, reason in cases:

            with self.subTest(reason=reason):

                frame = self.make_frame(
                    saliency=target
                )

                record = self.build(frame=frame)

                self.assertEqual(
                    record["spatial_status"],
                    "skipped",
                )

                self.assertEqual(
                    record["spatial_exclusion_reason"],
                    reason,
                )

                for metric in SPATIAL_NAMES:

                    self.assertIsNone(
                        record[metric]
                    )

                for metric in FIXATION_NAMES:

                    self.assertEqual(
                        record[f"{metric}_status"],
                        "valid",
                    )

    def test_degenerate_predictions_retained(self):

        for tensor in [
            self.uniform,
            torch.zeros_like(self.uniform),
        ]:

            prediction = self.make_prediction(
                prediction=tensor
            )

            record = self.build(
                prediction=prediction
            )

            self.assert_all_valid(record)

            self.assertEqual(
                record["cc"], 0.0
            )

            self.assertEqual(
                record["nss"], 0.0
            )

            self.assertEqual(
                record["fixation_auc"], 0.5
            )

            self.assertEqual(
                record["sauc"], 0.5
            )

    def test_insufficient_negative_candidates(self):

        pool = self.make_pool([
            self.frame
        ])

        record = self.build(pool=pool)

        self.assertEqual(
            record["spatial_status"], "valid"
        )

        self.assertEqual(
            record["nss_status"], "valid"
        )

        self.assertEqual(
            record["fixation_auc_status"],
            "valid",
        )

        self.assertIsNone(record["sauc"])

        self.assertEqual(
            record["sauc_status"], "skipped"
        )

        self.assertEqual(
            record["sauc_exclusion_reason"],
            "insufficient_negative_candidates",
        )

        self.assertEqual(
            record["sauc_repetitions"], 0
        )

    def test_scene_cut_eligibility(self):

        frame = self.make_frame(
            frame_index=2,
            is_scene_cut=True,
        )

        record = self.build(frame=frame)

        self.assertTrue(
            record["is_scene_cut"]
        )

        self.assert_all_valid(record)

    def test_metadata_preservation(self):

        frame = self.make_frame(
            frame_index=7,
            timestamp_seconds=0.24,
        )

        prediction = self.make_prediction(
            frame=frame,
            model_name="spatial_v1",
            inference_ms=8.25,
        )

        record = self.build(
            frame=frame,
            prediction=prediction,
        )

        self.assertEqual(
            record["model_name"], "spatial_v1"
        )

        self.assertEqual(record["video_id"], 1)

        self.assertEqual(record["frame_index"], 7)

        self.assertEqual(
            record["frame_id"],
            "0001_000007",
        )

        self.assertEqual(
            record["timestamp_seconds"], 0.24
        )

        self.assertEqual(
            record["inference_ms"], 8.25
        )

        self.assertEqual(
            record["original_height"],
            MODEL_SIZE[0],
        )

        self.assertEqual(
            record["original_width"],
            MODEL_SIZE[1],
        )

        self.assertEqual(
            record["fixation_count"], 2
        )

    def test_json_round_trip(self):

        complete = self.build()

        missing = self.build(
            frame=self.make_frame(
                missing_saliency=True,
                missing_fixation=True,
            )
        )

        for record in [complete, missing]:

            encoded = json.dumps(
                record,
                allow_nan=False,
                sort_keys=True,
            )

            decoded = json.loads(encoded)

            self.assertEqual(
                decoded, record
            )

    def test_csv_missing_values_and_zero_scores(self):

        frames = [
            self.make_frame(),
            self.make_frame(
                video_id=3,
                missing_fixation=True,
            ),
            self.make_frame(
                video_id=4,
                missing_saliency=True,
            ),
            self.make_frame(
                video_id=5,
                missing_saliency=True,
                fixation=np.zeros_like(
                    self.fixation
                ),
            ),
        ]

        pool = self.make_pool(
            frames + [self.reference_frame]
        )

        records = []

        for frame in frames:

            prediction = self.make_prediction(
                frame=frame,
                prediction=self.uniform,
            )

            records.append(
                self.build(
                    frame=frame,
                    prediction=prediction,
                    pool=pool,
                )
            )

        df = pd.DataFrame(
            records,
            columns=UNIFIED_FRAME_RECORD_COLUMNS,
        )

        csv_text = df.to_csv(
            index=False,
            float_format="%.17g",
        )

        loaded = pd.read_csv(
            io.StringIO(csv_text),
            dtype={"frame_id": str},
        )

        self.assertEqual(
            loaded.shape, (4, 31)
        )

        self.assertEqual(
            tuple(loaded.columns),
            tuple(UNIFIED_FRAME_RECORD_COLUMNS),
        )

        self.assertEqual(
            loaded["frame_id"].tolist(),
            [
                "0001_000001",
                "0003_000001",
                "0004_000001",
                "0005_000001",
            ],
        )

        self.assertEqual(
            loaded.loc[0, "cc"], 0.0
        )

        self.assertEqual(
            loaded.loc[0, "nss"], 0.0
        )

        self.assertEqual(
            loaded.loc[0, "fixation_auc"], 0.5
        )

        self.assertEqual(
            loaded.loc[0, "sauc"], 0.5
        )

        for metric in FIXATION_NAMES:

            self.assertTrue(
                pd.isna(loaded.loc[1, metric])
            )

        for metric in SPATIAL_NAMES:

            self.assertTrue(
                pd.isna(loaded.loc[2, metric])
            )

        self.assertEqual(
            loaded.loc[2, "nss"], 0.0
        )

        self.assertEqual(
            loaded.loc[2, "sauc"], 0.5
        )

        for metric in ALL_METRICS:

            self.assertTrue(
                pd.isna(loaded.loc[3, metric])
            )

        self.assertEqual(
            loaded.loc[3, "fixation_count"], 0
        )

        self.assertEqual(
            loaded.loc[1, "nss_exclusion_reason"],
            "missing_fixation_annotation",
        )

        self.assertEqual(
            loaded.loc[3, "nss_exclusion_reason"],
            "empty_fixation_map",
        )

        self.assertEqual(
            loaded["cc"].count(), 2
        )

        self.assertEqual(
            loaded["nss"].count(), 2
        )

        self.assertEqual(
            loaded["sauc"].count(), 2
        )

        self.assertEqual(
            loaded["nss"].mean(), 0.0
        )

        self.assertEqual(
            loaded["sauc"].mean(), 0.5
        )

    def test_reproducibility(self):

        first = self.build()

        second = self.build()

        self.assertEqual(first, second)

        self.assertEqual(
            json.dumps(
                first,
                sort_keys=True,
                allow_nan=False,
            ),
            json.dumps(
                second,
                sort_keys=True,
                allow_nan=False,
            ),
        )

    def test_sauc_repetition_count(self):

        for repetitions in [1, 3, 10]:

            with self.subTest(
                repetitions=repetitions
            ):

                record = self.build(
                    repetitions=repetitions
                )

                self.assertEqual(
                    record["sauc_status"],
                    "valid",
                )

                self.assertEqual(
                    record["sauc_repetitions"],
                    repetitions,
                )

    def test_invalid_fixation_metric_names(self):

        for names in [
            ["unknown"],
            ["nss", "nss"],
            ["cc"],
            [123],
            "nss",
            None,
        ]:

            with self.subTest(names=names):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    self.build(
                        fixation_names=names
                    )

    def test_invalid_spatial_metric_names(self):

        for names in [
            [],
            ["unknown"],
            ["cc", "cc"],
            ["nss"],
        ]:

            with self.subTest(names=names):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    self.build(
                        spatial_names=names
                    )

    def test_sauc_requires_pool(self):

        with self.assertRaises(
            (ValueError, TypeError)
        ):

            build_unified_frame_record(
                self.frame,
                self.make_prediction(),
                fixation_metric_names=("sauc",),
            )

    def test_unfinalized_pool(self):

        pool = VideoFixationPool()

        pool.add_frame(self.frame)

        with self.assertRaises(RuntimeError):

            self.build(pool=pool)

    def test_invalid_sauc_parameters(self):

        cases = [
            (0, 42),
            (-1, 42),
            (1.5, 42),
            (True, 42),
            (10, -1),
            (10, 2**32),
            (10, True),
        ]

        for repetitions, seed in cases:

            with self.subTest(
                repetitions=repetitions,
                seed=seed,
            ):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    self.build(
                        repetitions=repetitions,
                        seed=seed,
                    )

    def test_invalid_alignment(self):

        prediction = self.make_prediction(
            frame=self.reference_frame
        )

        with self.assertRaises(ValueError):

            self.build(
                prediction=prediction
            )

    def test_invalid_prediction_missing_annotations(self):

        frame = self.make_frame(
            missing_saliency=True,
            missing_fixation=True,
        )

        prediction = self.make_prediction(
            frame=frame,
            prediction=torch.full_like(
                self.uniform,
                float("nan"),
            ),
        )

        with self.assertRaises(ValueError):

            self.build(
                frame=frame,
                prediction=prediction,
            )

    def test_invalid_input_types(self):

        prediction = self.make_prediction()

        cases = [
            (None, prediction),
            (self.frame, None),
        ]

        for frame, pred in cases:

            with self.subTest(
                frame_type=type(frame),
                prediction_type=type(pred),
            ):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    build_unified_frame_record(
                        frame, pred
                    )

    def test_input_preservation(self):

        prediction = self.make_prediction()

        original_rgb = self.frame.rgb.clone()

        original_target = (
            self.frame.saliency.clone()
        )

        original_fixation = (
            self.frame.fixation_map.copy()
        )

        original_prediction = (
            prediction.prediction.clone()
        )

        original_pool = self.pool._pool.copy()

        self.build(prediction=prediction)

        self.assertTrue(
            torch.equal(
                self.frame.rgb,
                original_rgb,
            )
        )

        self.assertTrue(
            torch.equal(
                self.frame.saliency,
                original_target,
            )
        )

        self.assertTrue(
            torch.equal(
                prediction.prediction,
                original_prediction,
            )
        )

        np.testing.assert_array_equal(
            self.frame.fixation_map,
            original_fixation,
        )

        np.testing.assert_array_equal(
            self.pool._pool,
            original_pool,
        )


if __name__ == "__main__":
    unittest.main()
