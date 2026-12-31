"""Regression tests for common spatial evaluation."""

import unittest
from dataclasses import replace

import torch

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample,
    MODEL_SIZE
)

from evaluation.video.spatial_metrics import (
    evaluate_spatial_frame,
    validate_metric_names,
    SPATIAL_METRIC_NAMES
)

from evaluation.saliency_metrics import (
    compute_saliency_metrics
)


class TestSpatialMetrics(unittest.TestCase):

    def setUp(self):

        torch.manual_seed(42)

        self.target = torch.rand(1, *MODEL_SIZE)

        self.frame = FrameSample(
            video_id=41,
            frame_index=1,
            rgb=torch.rand(3, *MODEL_SIZE),
            original_size=(480, 640),
            saliency=self.target
        )

        self.prediction = PredictionSample(
            model_name="spatial_salicon",
            video_id=41,
            frame_index=1,
            prediction=self.target.clone()
        )

    def test_perfect_prediction(self):

        result = evaluate_spatial_frame(
            self.frame, self.prediction
        )

        self.assertAlmostEqual(result["cc"], 1.0, places=5)
        self.assertAlmostEqual(result["sim"], 1.0, places=5)
        self.assertAlmostEqual(result["kl"], 0.0, places=5)
        self.assertAlmostEqual(result["mse"], 0.0, places=7)

    def test_uniform_prediction(self):

        prediction = replace(
            self.prediction,
            prediction=torch.full_like(self.target, 0.5)
        )

        result = evaluate_spatial_frame(
            self.frame, prediction
        )

        self.assertAlmostEqual(result["cc"], 0.0, places=5)

    def test_inverted_prediction(self):

        prediction = replace(
            self.prediction,
            prediction=1.0 - self.target
        )

        result = evaluate_spatial_frame(
            self.frame, prediction
        )

        self.assertAlmostEqual(result["cc"], -1.0, places=5)

    def test_reference_equivalence(self):

        cases = {
            "perfect": self.target.clone(),
            "random": torch.rand_like(self.target),
            "uniform": torch.full_like(self.target, 0.5),
            "inverted": 1.0 - self.target,
            "zero": torch.zeros_like(self.target)
        }

        for name, tensor in cases.items():

            with self.subTest(prediction=name):

                prediction = replace(
                    self.prediction,
                    prediction=tensor
                )

                actual = evaluate_spatial_frame(
                    self.frame, prediction
                )

                reference = compute_saliency_metrics(
                    tensor.unsqueeze(0),
                    self.target.unsqueeze(0),
                    reduction="none"
                )

                for metric in SPATIAL_METRIC_NAMES:

                    self.assertIsInstance(
                        actual[metric], float
                    )

                    self.assertAlmostEqual(
                        actual[metric],
                        reference[metric].item(),
                        places=6
                    )

    def test_metric_subset(self):

        result = evaluate_spatial_frame(
            self.frame,
            self.prediction,
            metric_names=["sim", "cc"]
        )

        self.assertEqual(
            list(result), ["sim", "cc"]
        )

    def test_input_preservation(self):

        target_before = self.target.clone()

        prediction_before = (
            self.prediction.prediction.clone()
        )

        evaluate_spatial_frame(
            self.frame, self.prediction
        )

        self.assertTrue(
            torch.equal(
                self.frame.saliency, target_before
            )
        )

        self.assertTrue(
            torch.equal(
                self.prediction.prediction,
                prediction_before
            )
        )

    def test_gradient_free_output(self):

        prediction = replace(
            self.prediction,
            prediction=self.target.clone().requires_grad_(True)
        )

        result = evaluate_spatial_frame(
            self.frame, prediction
        )

        self.assertIsNone(prediction.prediction.grad)

        self.assertTrue(
            all(isinstance(v, float) for v in result.values())
        )

    def test_missing_ground_truth(self):

        with self.assertRaises(ValueError):

            evaluate_spatial_frame(
                replace(self.frame, saliency=None),
                self.prediction
            )

    def test_invalid_alignment(self):

        for changes in [
            {"video_id": 42},
            {"frame_index": 2}
        ]:

            with self.subTest(changes=changes):

                with self.assertRaises(ValueError):

                    evaluate_spatial_frame(
                        self.frame,
                        replace(self.prediction, **changes)
                    )

    def test_invalid_metric_names(self):

        cases = [
            [],
            "cc",
            ["unknown"],
            ["cc", "cc"],
            [123],
            None
        ]

        for names in cases:

            with self.subTest(names=names):

                with self.assertRaises(ValueError):
                    validate_metric_names(names)

    def test_invalid_input_types(self):

        for frame, prediction in [
            (None, self.prediction),
            (self.frame, None)
        ]:

            with self.assertRaises(ValueError):

                evaluate_spatial_frame(
                    frame, prediction
                )

    def test_nonfinite_prediction(self):

        prediction = replace(
            self.prediction,
            prediction=torch.full_like(
                self.target, float("nan")
            )
        )

        with self.assertRaises(ValueError):

            evaluate_spatial_frame(
                self.frame, prediction
            )


if __name__ == "__main__":
    unittest.main()
