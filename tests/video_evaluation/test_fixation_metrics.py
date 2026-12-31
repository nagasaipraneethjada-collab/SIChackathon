import unittest

import numpy as np
import torch

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample,
    MODEL_SIZE,
)

from evaluation.video.fixation_metrics import (
    classify_fixation_map,
    validate_fixation_metric_names,
    prepare_fixation_prediction,
    evaluate_fixation_frame,
)

from evaluation.fixation_metrics import (
    nss_metric,
    auc_judd_metric,
)


class TestVideoFixationMetrics(unittest.TestCase):

    def setUp(self):

        height, width = MODEL_SIZE

        self.rgb = torch.zeros(
            3, height, width,
            dtype=torch.float32,
        )

        self.target = torch.zeros(
            1, height, width,
            dtype=torch.float32,
        )

        self.target[:, 40:100, 50:120] = 1.0

        self.fixation = np.zeros(
            MODEL_SIZE,
            dtype=np.uint8,
        )

        self.fixation[60, 80] = 1
        self.fixation[70, 90] = 1

        self.uniform = torch.full(
            (1, height, width),
            0.5,
            dtype=torch.float32,
        )

        self.ideal = torch.from_numpy(
            self.fixation.astype(np.float32)
        ).unsqueeze(0)

    def make_frame(
        self,
        fixation_map,
        with_saliency=True,
        original_size=MODEL_SIZE,
    ):

        return FrameSample(
            video_id=1,
            frame_index=1,
            rgb=self.rgb.clone(),
            original_size=original_size,
            saliency=(
                self.target.clone()
                if with_saliency
                else None
            ),
            fixation_map=fixation_map,
        )

    def make_prediction(
        self,
        prediction=None,
        video_id=1,
    ):

        if prediction is None:
            prediction = self.uniform

        return PredictionSample(
            model_name="fixation_test",
            video_id=video_id,
            frame_index=1,
            prediction=prediction.clone(),
        )

    def test_fixation_quality_classification(self):

        cases = [
            (None, "missing"),
            (
                np.zeros_like(self.fixation),
                "empty",
            ),
            (
                np.ones_like(self.fixation),
                "all_positive",
            ),
            (self.fixation, "valid"),
        ]

        for fixation, expected in cases:

            with self.subTest(expected=expected):

                self.assertEqual(
                    classify_fixation_map(fixation),
                    expected,
                )

    def test_invalid_fixation_maps(self):

        cases = [
            np.array([], dtype=np.uint8),
            np.zeros((0, 2), dtype=np.uint8),
            np.zeros((2, 2, 2), dtype=np.uint8),
            np.full((2, 2), 2),
            np.full((2, 2), np.nan),
        ]

        for fixation in cases:

            with self.subTest(shape=fixation.shape):

                with self.assertRaises(ValueError):

                    classify_fixation_map(fixation)

    def test_metric_name_validation(self):

        self.assertEqual(
            validate_fixation_metric_names(
                ["nss", "fixation_auc"]
            ),
            ("nss", "fixation_auc"),
        )

        invalid = [
            [],
            ["unknown"],
            ["nss", "nss"],
            ["sauc"],
            [123],
            "nss",
        ]

        for names in invalid:

            with self.subTest(names=names):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    validate_fixation_metric_names(
                        names
                    )

    def test_ideal_prediction(self):

        frame = self.make_frame(
            self.fixation
        )

        prediction = self.make_prediction(
            self.ideal
        )

        result = evaluate_fixation_frame(
            frame, prediction
        )

        self.assertEqual(
            result["nss_status"], "valid"
        )

        self.assertEqual(
            result["fixation_auc_status"], "valid"
        )

        self.assertGreater(
            result["nss"], 0.0
        )

        self.assertAlmostEqual(
            result["fixation_auc"],
            1.0,
            places=12,
        )

    def test_inverted_prediction(self):

        frame = self.make_frame(
            self.fixation
        )

        prediction = self.make_prediction(
            1.0 - self.ideal
        )

        result = evaluate_fixation_frame(
            frame, prediction
        )

        self.assertLess(
            result["nss"], 0.0
        )

        self.assertAlmostEqual(
            result["fixation_auc"],
            0.0,
            places=12,
        )

    def test_uniform_prediction(self):

        frame = self.make_frame(
            self.fixation
        )

        result = evaluate_fixation_frame(
            frame,
            self.make_prediction(),
        )

        self.assertEqual(result["nss"], 0.0)

        self.assertEqual(
            result["fixation_auc"], 0.5
        )

        self.assertEqual(
            result["nss_status"], "valid"
        )

        self.assertEqual(
            result["fixation_auc_status"], "valid"
        )

    def test_zero_prediction(self):

        frame = self.make_frame(
            self.fixation
        )

        prediction = self.make_prediction(
            torch.zeros_like(self.uniform)
        )

        result = evaluate_fixation_frame(
            frame, prediction
        )

        self.assertEqual(result["nss"], 0.0)

        self.assertEqual(
            result["fixation_auc"], 0.5
        )

    def test_missing_fixation_annotation(self):

        result = evaluate_fixation_frame(
            self.make_frame(None),
            self.make_prediction(),
        )

        self.assertEqual(
            result["fixation_quality"], "missing"
        )

        for metric in ("nss", "fixation_auc"):

            self.assertIsNone(result[metric])

            self.assertEqual(
                result[f"{metric}_status"],
                "skipped",
            )

            self.assertEqual(
                result[f"{metric}_exclusion_reason"],
                "missing_fixation_annotation",
            )

    def test_empty_fixation_annotation(self):

        result = evaluate_fixation_frame(
            self.make_frame(
                np.zeros_like(self.fixation)
            ),
            self.make_prediction(),
        )

        self.assertEqual(
            result["fixation_quality"], "empty"
        )

        for metric in ("nss", "fixation_auc"):

            self.assertIsNone(result[metric])

            self.assertEqual(
                result[f"{metric}_status"],
                "skipped",
            )

            self.assertEqual(
                result[f"{metric}_exclusion_reason"],
                "empty_fixation_map",
            )

    def test_all_positive_fixation_annotation(self):

        result = evaluate_fixation_frame(
            self.make_frame(
                np.ones_like(self.fixation)
            ),
            self.make_prediction(),
        )

        self.assertEqual(
            result["fixation_quality"],
            "all_positive",
        )

        self.assertEqual(
            result["nss_status"], "valid"
        )

        self.assertAlmostEqual(
            result["nss"], 0.0, places=7
        )

        self.assertIsNone(
            result["fixation_auc"]
        )

        self.assertEqual(
            result["fixation_auc_status"],
            "skipped",
        )

        self.assertEqual(
            result["fixation_auc_exclusion_reason"],
            "no_nonfixation_pixels",
        )

    def test_missing_saliency_independence(self):

        frame = self.make_frame(
            self.fixation,
            with_saliency=False,
        )

        result = evaluate_fixation_frame(
            frame,
            self.make_prediction(),
        )

        self.assertEqual(
            result["nss_status"], "valid"
        )

        self.assertEqual(
            result["fixation_auc_status"], "valid"
        )

    def test_metric_subset(self):

        frame = self.make_frame(
            self.fixation
        )

        prediction = self.make_prediction()

        for requested, omitted in [
            ("nss", "fixation_auc"),
            ("fixation_auc", "nss"),
        ]:

            with self.subTest(requested=requested):

                result = evaluate_fixation_frame(
                    frame,
                    prediction,
                    metric_names=[requested],
                )

                self.assertEqual(
                    result[f"{requested}_status"],
                    "valid",
                )

                self.assertIsNone(result[omitted])

                self.assertEqual(
                    result[f"{omitted}_status"],
                    "not_requested",
                )

                self.assertIsNone(
                    result[f"{omitted}_exclusion_reason"]
                )

    def test_variable_annotation_resolution(self):

        for size in [
            (192, 256),
            (480, 640),
            (360, 640),
            (720, 1280),
        ]:

            with self.subTest(size=size):

                fixation = np.zeros(
                    size, dtype=np.uint8
                )

                fixation[10, 20] = 1

                frame = self.make_frame(
                    fixation,
                    original_size=size,
                )

                prediction = self.make_prediction()

                resized = prepare_fixation_prediction(
                    frame, prediction
                )

                self.assertEqual(
                    resized.shape, size
                )

                self.assertTrue(
                    np.isfinite(resized).all()
                )

                np.testing.assert_allclose(
                    resized, 0.5,
                    atol=1e-7,
                    rtol=0,
                )

    def test_reference_equivalence(self):

        generator = torch.Generator()

        generator.manual_seed(42)

        random_prediction = torch.rand(
            (1, *MODEL_SIZE),
            generator=generator,
        )

        frame = self.make_frame(
            self.fixation
        )

        prediction = self.make_prediction(
            random_prediction
        )

        result = evaluate_fixation_frame(
            frame, prediction
        )

        reference_map = (
            random_prediction[0].numpy()
        )

        self.assertAlmostEqual(
            result["nss"],
            nss_metric(
                reference_map, self.fixation
            ),
            places=6,
        )

        self.assertAlmostEqual(
            result["fixation_auc"],
            auc_judd_metric(
                reference_map, self.fixation
            ),
            places=12,
        )

    def test_invalid_frame_alignment(self):

        frame = self.make_frame(
            self.fixation
        )

        prediction = self.make_prediction(
            video_id=2
        )

        with self.assertRaises(ValueError):

            evaluate_fixation_frame(
                frame, prediction
            )

    def test_invalid_prediction_with_missing_fixations(self):

        frame = self.make_frame(None)

        invalid = torch.full_like(
            self.uniform, float("nan")
        )

        prediction = self.make_prediction(
            invalid
        )

        with self.assertRaises(ValueError):

            evaluate_fixation_frame(
                frame, prediction
            )

    def test_input_preservation(self):

        frame = self.make_frame(
            self.fixation.copy()
        )

        prediction = self.make_prediction(
            self.ideal
        )

        original_fixation = (
            frame.fixation_map.copy()
        )

        original_rgb = frame.rgb.clone()

        original_saliency = (
            frame.saliency.clone()
        )

        original_prediction = (
            prediction.prediction.clone()
        )

        evaluate_fixation_frame(
            frame, prediction
        )

        np.testing.assert_array_equal(
            frame.fixation_map,
            original_fixation,
        )

        self.assertTrue(
            torch.equal(
                frame.rgb, original_rgb
            )
        )

        self.assertTrue(
            torch.equal(
                frame.saliency,
                original_saliency,
            )
        )

        self.assertTrue(
            torch.equal(
                prediction.prediction,
                original_prediction,
            )
        )


if __name__ == "__main__":
    unittest.main()
