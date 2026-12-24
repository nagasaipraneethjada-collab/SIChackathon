import unittest

import numpy as np
import torch

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample,
    MODEL_SIZE,
)

from evaluation.video.fixation_pool import (
    VideoFixationPool,
)

from evaluation.video.shuffled_auc import (
    SAUC_PROTOCOL,
    validate_sauc_parameters,
    create_frame_rng,
    evaluate_sauc_frame,
)


def pairwise_auc(positive_scores, negative_scores):
    """Independent AUC reference using pairwise comparisons."""

    positive = np.asarray(
        positive_scores, dtype=np.float64
    ).reshape(-1, 1)

    negative = np.asarray(
        negative_scores, dtype=np.float64
    ).reshape(1, -1)

    wins = np.count_nonzero(
        positive > negative
    )

    ties = np.count_nonzero(
        positive == negative
    )

    return float(
        (wins + 0.5 * ties)
        / (positive.size * negative.size)
    )


class TestVideoShuffledAUC(unittest.TestCase):

    def setUp(self):

        self.rgb = torch.zeros(
            (3, *MODEL_SIZE),
            dtype=torch.float32,
        )

        self.frame = self.make_frame(
            1,
            points=[
                (20, 20),
                (40, 40),
                (60, 60),
            ],
        )

        self.other1 = self.make_frame(
            2,
            points=[
                (80, 80),
                (100, 100),
                (120, 120),
            ],
        )

        self.other2 = self.make_frame(
            3,
            points=[
                (140, 140),
                (160, 160),
                (180, 100),
            ],
        )

        self.pool = self.make_pool([
            self.frame,
            self.other1,
            self.other2,
        ])

        self.ideal = torch.from_numpy(
            self.frame.fixation_map.astype(
                np.float32
            )
        ).unsqueeze(0)

        self.uniform = torch.full(
            (1, *MODEL_SIZE),
            0.5,
            dtype=torch.float32,
        )

        generator = torch.Generator()

        generator.manual_seed(42)

        self.random_prediction = torch.rand(
            (1, *MODEL_SIZE),
            generator=generator,
        )

    def make_frame(
        self,
        video_id,
        frame_index=1,
        points=(),
        missing=False,
        all_positive=False,
        is_scene_cut=False,
    ):

        if missing:

            fixation = None

        elif all_positive:

            fixation = np.ones(
                MODEL_SIZE,
                dtype=np.uint8,
            )

        else:

            fixation = np.zeros(
                MODEL_SIZE,
                dtype=np.uint8,
            )

            for x, y in points:

                fixation[y, x] = 1

        return FrameSample(
            video_id=video_id,
            frame_index=frame_index,
            rgb=self.rgb.clone(),
            original_size=MODEL_SIZE,
            saliency=None,
            fixation_map=fixation,
            is_scene_cut=is_scene_cut,
        )

    def make_pool(self, frames):

        pool = VideoFixationPool()

        for frame in frames:

            pool.add_frame(frame)

        pool.finalize()

        return pool

    def make_prediction(
        self,
        prediction=None,
        frame=None,
        model_name="sauc_test",
    ):

        if frame is None:

            frame = self.frame

        if prediction is None:

            prediction = self.random_prediction

        return PredictionSample(
            model_name=model_name,
            video_id=frame.video_id,
            frame_index=frame.frame_index,
            prediction=prediction.clone(),
        )

    def evaluate(
        self,
        prediction=None,
        frame=None,
        pool=None,
        repetitions=10,
        seed=42,
        model_name="sauc_test",
    ):

        if frame is None:

            frame = self.frame

        if pool is None:

            pool = self.pool

        sample = self.make_prediction(
            prediction=prediction,
            frame=frame,
            model_name=model_name,
        )

        return evaluate_sauc_frame(
            frame,
            sample,
            pool,
            repetitions=repetitions,
            seed=seed,
        )

    def assert_valid_result(
        self, result, repetitions=10
    ):

        self.assertEqual(
            result["sauc_status"], "valid"
        )

        self.assertIsNone(
            result["sauc_exclusion_reason"]
        )

        self.assertEqual(
            result["sauc_repetitions"],
            repetitions,
        )

        self.assertIsInstance(
            result["sauc"], float
        )

        self.assertTrue(
            np.isfinite(result["sauc"])
        )

        self.assertGreaterEqual(
            result["sauc"], 0.0
        )

        self.assertLessEqual(
            result["sauc"], 1.0
        )

    def assert_skipped_result(
        self, result, reason
    ):

        self.assertIsNone(result["sauc"])

        self.assertEqual(
            result["sauc_status"], "skipped"
        )

        self.assertEqual(
            result["sauc_exclusion_reason"],
            reason,
        )

        self.assertEqual(
            result["sauc_repetitions"], 0
        )

    def test_protocol_identifier(self):

        self.assertEqual(
            SAUC_PROTOCOL,
            "custom_cross_video",
        )

    def test_pairwise_reference_sanity(self):

        cases = [
            ([1, 1], [0, 0], 1.0),
            ([0, 0], [1, 1], 0.0),
            ([1, 1], [1, 1], 0.5),
            ([0, 1], [0, 1], 0.5),
            ([0.5, 1], [0, 0.5], 0.875),
        ]

        for positive, negative, expected in cases:

            with self.subTest(
                positive=positive,
                negative=negative,
            ):

                self.assertAlmostEqual(
                    pairwise_auc(
                        positive, negative
                    ),
                    expected,
                    places=12,
                )

    def test_ideal_prediction(self):

        result = self.evaluate(self.ideal)

        self.assert_valid_result(result)

        self.assertAlmostEqual(
            result["sauc"], 1.0, places=12
        )

    def test_inverted_prediction(self):

        result = self.evaluate(
            1.0 - self.ideal
        )

        self.assert_valid_result(result)

        self.assertAlmostEqual(
            result["sauc"], 0.0, places=12
        )

    def test_uniform_prediction(self):

        result = self.evaluate(self.uniform)

        self.assert_valid_result(result)

        self.assertEqual(
            result["sauc"], 0.5
        )

    def test_zero_prediction(self):

        result = self.evaluate(
            torch.zeros_like(self.uniform)
        )

        self.assert_valid_result(result)

        self.assertEqual(
            result["sauc"], 0.5
        )

    def test_random_prediction_range(self):

        result = self.evaluate()

        self.assert_valid_result(result)

    def test_independent_pairwise_equivalence(self):

        result = self.evaluate(
            repetitions=10,
            seed=42,
        )

        flat = (
            self.random_prediction[0]
            .numpy()
            .reshape(-1)
        )

        positive_indices = np.flatnonzero(
            self.frame.fixation_map
        )

        positive_scores = flat[
            positive_indices
        ]

        rng = create_frame_rng(
            self.frame, 42
        )

        reference_scores = []

        for _ in range(10):

            negative_indices = (
                self.pool.sample_negatives(
                    self.frame,
                    count=len(positive_indices),
                    rng=rng,
                )
            )

            reference_scores.append(
                pairwise_auc(
                    positive_scores,
                    flat[negative_indices],
                )
            )

        expected = float(
            np.mean(
                reference_scores,
                dtype=np.float64,
            )
        )

        self.assert_valid_result(result)

        self.assertAlmostEqual(
            result["sauc"],
            expected,
            places=12,
        )

    def test_repeated_evaluation_reproducibility(self):

        first = self.evaluate()

        for _ in range(5):

            self.assertEqual(
                self.evaluate(),
                first,
            )

    def test_independent_pool_reproducibility(self):

        other_pool = self.make_pool([
            self.frame,
            self.other1,
            self.other2,
        ])

        first = self.evaluate()

        second = self.evaluate(
            pool=other_pool
        )

        self.assertEqual(first, second)

    def test_model_name_independence(self):

        first = self.evaluate(
            model_name="model_a"
        )

        second = self.evaluate(
            model_name="model_b"
        )

        self.assertEqual(first, second)

    def test_evaluation_order_independence(self):

        frames = [
            self.frame,
            self.other1,
            self.other2,
        ]

        forward = {
            frame.frame_id: self.evaluate(
                frame=frame
            )
            for frame in frames
        }

        reverse = {
            frame.frame_id: self.evaluate(
                frame=frame
            )
            for frame in reversed(frames)
        }

        self.assertEqual(forward, reverse)

    def test_frame_rng_reproducibility(self):

        first = create_frame_rng(
            self.frame, 42
        ).integers(
            0, 2**31, size=32
        )

        second = create_frame_rng(
            self.frame, 42
        ).integers(
            0, 2**31, size=32
        )

        np.testing.assert_array_equal(
            first, second
        )

    def test_frame_rng_identity_and_seed(self):

        another_frame = self.make_frame(
            1,
            frame_index=2,
            points=[(20, 20)],
        )

        original = create_frame_rng(
            self.frame, 42
        ).integers(
            0, 2**31, size=32
        )

        different_video = create_frame_rng(
            self.other1, 42
        ).integers(
            0, 2**31, size=32
        )

        different_frame = create_frame_rng(
            another_frame, 42
        ).integers(
            0, 2**31, size=32
        )

        different_seed = create_frame_rng(
            self.frame, 43
        ).integers(
            0, 2**31, size=32
        )

        for candidate in [
            different_video,
            different_frame,
            different_seed,
        ]:

            self.assertFalse(
                np.array_equal(
                    original, candidate
                )
            )

    def test_repetition_count(self):

        for repetitions in [1, 3, 10, 20]:

            with self.subTest(
                repetitions=repetitions
            ):

                result = self.evaluate(
                    repetitions=repetitions
                )

                self.assert_valid_result(
                    result,
                    repetitions=repetitions,
                )

    def test_missing_fixation_annotation(self):

        frame = self.make_frame(
            4, missing=True
        )

        result = self.evaluate(frame=frame)

        self.assert_skipped_result(
            result,
            "missing_fixation_annotation",
        )

    def test_empty_fixation_annotation(self):

        frame = self.make_frame(4)

        result = self.evaluate(frame=frame)

        self.assert_skipped_result(
            result,
            "empty_fixation_map",
        )

    def test_all_positive_annotation(self):

        frame = self.make_frame(
            4, all_positive=True
        )

        result = self.evaluate(frame=frame)

        self.assert_skipped_result(
            result,
            "no_nonfixation_pixels",
        )

    def test_insufficient_negative_candidates(self):

        other = self.make_frame(
            2, points=[(100, 100)]
        )

        pool = self.make_pool([
            self.frame, other
        ])

        result = self.evaluate(pool=pool)

        self.assert_skipped_result(
            result,
            "insufficient_negative_candidates",
        )

    def test_single_video_pool(self):

        pool = self.make_pool([
            self.frame
        ])

        result = self.evaluate(pool=pool)

        self.assert_skipped_result(
            result,
            "insufficient_negative_candidates",
        )

    def test_empty_pool(self):

        pool = self.make_pool([])

        result = self.evaluate(pool=pool)

        self.assert_skipped_result(
            result,
            "insufficient_negative_candidates",
        )

    def test_scene_cut_eligibility(self):

        frame = self.make_frame(
            1,
            frame_index=2,
            points=[
                (20, 20),
                (40, 40),
                (60, 60),
            ],
            is_scene_cut=True,
        )

        result = self.evaluate(
            prediction=self.ideal,
            frame=frame,
        )

        self.assert_valid_result(result)

        self.assertEqual(
            result["sauc"], 1.0
        )

    def test_missing_saliency_independence(self):

        self.assertIsNone(
            self.frame.saliency
        )

        result = self.evaluate()

        self.assert_valid_result(result)

    def test_invalid_repetition_parameters(self):

        for repetitions in [
            0, -1, 1.5, True, "10", None
        ]:

            with self.subTest(
                repetitions=repetitions
            ):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    validate_sauc_parameters(
                        repetitions, 42
                    )

    def test_invalid_seed_parameters(self):

        for seed in [
            -1, 2**32, 1.5,
            True, "42", None
        ]:

            with self.subTest(seed=seed):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    validate_sauc_parameters(
                        10, seed
                    )

    def test_valid_seed_boundaries(self):

        for seed in [0, 2**32 - 1]:

            with self.subTest(seed=seed):

                validate_sauc_parameters(
                    10, seed
                )

                result = self.evaluate(
                    seed=seed
                )

                self.assert_valid_result(
                    result
                )

    def test_invalid_frame_alignment(self):

        prediction = self.make_prediction(
            frame=self.other1
        )

        with self.assertRaises(ValueError):

            evaluate_sauc_frame(
                self.frame,
                prediction,
                self.pool,
            )

    def test_invalid_prediction(self):

        invalid = torch.full_like(
            self.uniform,
            float("nan"),
        )

        with self.assertRaises(ValueError):

            self.evaluate(
                prediction=invalid
            )

    def test_invalid_prediction_missing_annotation(self):

        frame = self.make_frame(
            4, missing=True
        )

        invalid = torch.full_like(
            self.uniform,
            float("nan"),
        )

        with self.assertRaises(ValueError):

            self.evaluate(
                prediction=invalid,
                frame=frame,
            )

    def test_unfinalized_pool(self):

        pool = VideoFixationPool()

        pool.add_frame(self.frame)

        with self.assertRaises(RuntimeError):

            self.evaluate(pool=pool)

    def test_invalid_input_types(self):

        prediction = self.make_prediction()

        cases = [
            (None, prediction, self.pool),
            (self.frame, None, self.pool),
            (self.frame, prediction, None),
        ]

        for frame, pred, pool in cases:

            with self.subTest(
                frame_type=type(frame),
                prediction_type=type(pred),
                pool_type=type(pool),
            ):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    evaluate_sauc_frame(
                        frame, pred, pool
                    )

    def test_input_preservation(self):

        prediction = self.make_prediction()

        original_prediction = (
            prediction.prediction.clone()
        )

        original_fixation = (
            self.frame.fixation_map.copy()
        )

        original_rgb = self.frame.rgb.clone()

        original_pool = self.pool._pool.copy()

        evaluate_sauc_frame(
            self.frame,
            prediction,
            self.pool,
        )

        self.assertTrue(
            torch.equal(
                prediction.prediction,
                original_prediction,
            )
        )

        self.assertTrue(
            torch.equal(
                self.frame.rgb,
                original_rgb,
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
