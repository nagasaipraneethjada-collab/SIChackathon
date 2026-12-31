"""Regression tests for saliency map quality."""

import unittest

import torch

from evaluation.video.contracts import MODEL_SIZE

from evaluation.video.map_quality import (
    classify_saliency_map,
    get_spatial_exclusion_reason
)


class TestMapQuality(unittest.TestCase):

    def setUp(self):

        torch.manual_seed(42)

        self.shape = (1, *MODEL_SIZE)

    def test_missing_map(self):

        self.assertEqual(
            classify_saliency_map(None),
            "missing"
        )

    def test_zero_map(self):

        self.assertEqual(
            classify_saliency_map(
                torch.zeros(self.shape)
            ),
            "all_zero"
        )

    def test_constant_maps(self):

        for value in [0.1, 0.5, 1.0]:

            with self.subTest(value=value):

                self.assertEqual(
                    classify_saliency_map(
                        torch.full(self.shape, value)
                    ),
                    "constant"
                )

    def test_nonconstant_map(self):

        self.assertEqual(
            classify_saliency_map(
                torch.rand(self.shape)
            ),
            "nonconstant"
        )

    def test_sparse_map(self):

        saliency = torch.zeros(self.shape)

        saliency[0, 96, 128] = 1.0

        self.assertEqual(
            classify_saliency_map(saliency),
            "nonconstant"
        )

    def test_near_constant_map(self):

        saliency = torch.full(self.shape, 0.5)

        saliency[0, 96, 128] = 0.500001

        self.assertEqual(
            classify_saliency_map(saliency),
            "nonconstant"
        )

    def test_low_intensity_map(self):

        saliency = torch.rand(self.shape) * 1e-7

        self.assertEqual(
            classify_saliency_map(saliency),
            "nonconstant"
        )

    def test_exclusion_policy(self):

        cases = {
            "missing": "missing_saliency",
            "all_zero": "empty_saliency",
            "constant": "constant_saliency",
            "nonconstant": None
        }

        for status, expected in cases.items():

            with self.subTest(status=status):

                self.assertEqual(
                    get_spatial_exclusion_reason(status),
                    expected
                )

    def test_invalid_status(self):

        with self.assertRaises(ValueError):

            get_spatial_exclusion_reason("unknown")

    def test_invalid_maps(self):

        cases = {
            "shape": torch.zeros(*MODEL_SIZE),
            "dtype": torch.zeros(self.shape).double(),
            "negative": torch.full(self.shape, -1.0),
            "range": torch.full(self.shape, 2.0),
            "nan": torch.full(self.shape, float("nan")),
            "inf": torch.full(self.shape, float("inf"))
        }

        for name, saliency in cases.items():

            with self.subTest(case=name):

                with self.assertRaises(ValueError):

                    classify_saliency_map(saliency)


if __name__ == "__main__":
    unittest.main()
