import unittest

import numpy as np
import torch

from evaluation.video.contracts import (
    FrameSample,
    MODEL_SIZE,
)

from evaluation.video.fixation_pool import (
    VideoFixationPool,
    InsufficientNegativeCandidates,
)


class TestVideoFixationPool(unittest.TestCase):

    def setUp(self):

        self.rgb = torch.zeros(
            (3, *MODEL_SIZE),
            dtype=torch.float32,
        )

    def make_frame(
        self,
        video_id,
        frame_index=1,
        points=(),
        size=(100, 100),
        missing=False,
        all_positive=False,
    ):

        if missing:

            fixation = None

        elif all_positive:

            fixation = np.ones(
                size, dtype=np.uint8
            )

        else:

            fixation = np.zeros(
                size, dtype=np.uint8
            )

            for x, y in points:

                fixation[y, x] = 1

        return FrameSample(
            video_id=video_id,
            frame_index=frame_index,
            rgb=self.rgb.clone(),
            original_size=size,
            saliency=None,
            fixation_map=fixation,
        )

    def make_standard_pool(self):

        frames = [
            self.make_frame(
                1,
                points=[(10, 10), (20, 20)],
            ),
            self.make_frame(
                1,
                frame_index=2,
                points=[(30, 30), (40, 40)],
            ),
            self.make_frame(
                2,
                points=[(10, 10), (50, 50)],
            ),
            self.make_frame(
                2,
                frame_index=2,
                points=[(60, 60), (70, 70)],
            ),
            self.make_frame(
                3,
                points=[(80, 80), (90, 90)],
            ),
        ]

        pool = VideoFixationPool()

        for frame in frames:

            self.assertTrue(
                pool.add_frame(frame)
            )

        return pool, frames

    def sample(self, pool, frame, count, seed=42):

        return pool.sample_negatives(
            frame,
            count=count,
            rng=np.random.default_rng(seed),
        )

    def test_initial_pool(self):

        pool = VideoFixationPool()

        self.assertFalse(pool.finalized)

        self.assertEqual(pool.frame_count, 0)

        self.assertEqual(pool.video_count, 0)

        self.assertEqual(pool.total_points, 0)

        self.assertEqual(pool.memory_bytes, 0)

    def test_registration_statistics(self):

        pool, frames = self.make_standard_pool()

        self.assertEqual(pool.frame_count, 5)

        self.assertEqual(pool.video_count, 3)

        self.assertEqual(pool.total_points, 10)

        pool.finalize()

        self.assertEqual(pool.frame_count, 5)

        self.assertEqual(pool.video_count, 3)

        self.assertEqual(pool.total_points, 10)

        self.assertEqual(pool.memory_bytes, 80)

    def test_finalization(self):

        pool, _ = self.make_standard_pool()

        returned = pool.finalize()

        self.assertIs(returned, pool)

        self.assertTrue(pool.finalized)

        self.assertEqual(
            pool._pool.dtype, np.float32
        )

        self.assertEqual(
            pool._pool.shape, (10, 2)
        )

        self.assertFalse(
            pool._pool.flags.writeable
        )

        self.assertEqual(len(pool._chunks), 0)

        with self.assertRaises(ValueError):

            pool._pool[0, 0] = 0.5

    def test_finalization_idempotence(self):

        pool, frames = self.make_standard_pool()

        pool.finalize()

        original = pool._pool.copy()

        first = self.sample(
            pool, frames[0], 5
        )

        pool.finalize()

        second = self.sample(
            pool, frames[0], 5
        )

        np.testing.assert_array_equal(
            pool._pool, original
        )

        np.testing.assert_array_equal(
            first, second
        )

    def test_duplicate_frame_registration(self):

        pool = VideoFixationPool()

        frame = self.make_frame(
            1, points=[(10, 10)]
        )

        pool.add_frame(frame)

        with self.assertRaises(ValueError):

            pool.add_frame(frame)

        self.assertEqual(pool.frame_count, 1)

        self.assertEqual(pool.total_points, 1)

    def test_registration_after_finalization(self):

        pool, _ = self.make_standard_pool()

        pool.finalize()

        frame = self.make_frame(
            4, points=[(15, 15)]
        )

        with self.assertRaises(RuntimeError):

            pool.add_frame(frame)

    def test_sampling_before_finalization(self):

        pool, frames = self.make_standard_pool()

        with self.assertRaises(RuntimeError):

            self.sample(
                pool, frames[0], 2
            )

    def test_cross_video_exclusion(self):

        pool, frames = self.make_standard_pool()

        pool.finalize()

        negatives = self.sample(
            pool, frames[0], 5
        )

        expected = {
            50 * 100 + 50,
            60 * 100 + 60,
            70 * 100 + 70,
            80 * 100 + 80,
            90 * 100 + 90,
        }

        self.assertEqual(
            set(negatives.tolist()),
            expected,
        )

        self.assertEqual(
            negatives.dtype, np.int64
        )

        self.assertEqual(
            negatives.shape, (5,)
        )

    def test_positive_pixel_exclusion(self):

        pool, frames = self.make_standard_pool()

        pool.finalize()

        for seed in range(10):

            with self.subTest(seed=seed):

                negatives = self.sample(
                    pool,
                    frames[0],
                    5,
                    seed=seed,
                )

                positive_indices = np.flatnonzero(
                    frames[0].fixation_map
                )

                self.assertFalse(
                    np.isin(
                        negatives,
                        positive_indices,
                    ).any()
                )

    def test_variable_resolution_projection(self):

        current = self.make_frame(
            1,
            points=[(1, 1)],
            size=(480, 640),
        )

        source = self.make_frame(
            2,
            points=[(10, 20), (30, 40)],
            size=(100, 100),
        )

        pool = VideoFixationPool()

        pool.add_frame(current)

        pool.add_frame(source)

        pool.finalize()

        negatives = self.sample(
            pool, current, 2
        )

        expected = set()

        for x, y in [(10, 20), (30, 40)]:

            projected_x = int(
                (x + 0.5) / 100 * 640
            )

            projected_y = int(
                (y + 0.5) / 100 * 480
            )

            expected.add(
                projected_y * 640
                + projected_x
            )

        self.assertEqual(
            set(negatives.tolist()),
            expected,
        )

        self.assertTrue(
            (negatives >= 0).all()
        )

        self.assertTrue(
            (negatives < 480 * 640).all()
        )

    def test_deterministic_sampling(self):

        pool, frames = self.make_standard_pool()

        pool.finalize()

        rng1 = np.random.default_rng(42)

        rng2 = np.random.default_rng(42)

        for repetition in range(10):

            with self.subTest(
                repetition=repetition
            ):

                first = pool.sample_negatives(
                    frames[0],
                    count=3,
                    rng=rng1,
                )

                second = pool.sample_negatives(
                    frames[0],
                    count=3,
                    rng=rng2,
                )

                np.testing.assert_array_equal(
                    first, second
                )

    def test_independent_pool_reproducibility(self):

        first, frames1 = (
            self.make_standard_pool()
        )

        second, frames2 = (
            self.make_standard_pool()
        )

        first.finalize()

        second.finalize()

        np.testing.assert_array_equal(
            first._pool,
            second._pool,
        )

        np.testing.assert_array_equal(
            self.sample(
                first, frames1[0], 4
            ),
            self.sample(
                second, frames2[0], 4
            ),
        )

    def test_duplicate_projected_locations(self):

        current = self.make_frame(
            1, points=[(10, 10)]
        )

        other1 = self.make_frame(
            2, points=[(30, 30)]
        )

        other2 = self.make_frame(
            3, points=[(30, 30)]
        )

        pool = VideoFixationPool()

        for frame in [
            current, other1, other2
        ]:

            pool.add_frame(frame)

        pool.finalize()

        negatives = self.sample(
            pool, current, 2
        )

        np.testing.assert_array_equal(
            negatives,
            np.array(
                [3030, 3030],
                dtype=np.int64,
            ),
        )

        with self.assertRaises(
            InsufficientNegativeCandidates
        ):

            self.sample(
                pool, current, 3
            )

    def test_insufficient_negative_candidates(self):

        pool, frames = self.make_standard_pool()

        pool.finalize()

        with self.assertRaises(
            InsufficientNegativeCandidates
        ):

            self.sample(
                pool, frames[0], 6
            )

    def test_single_video_pool(self):

        frame = self.make_frame(
            1,
            points=[(10, 10), (20, 20)],
        )

        pool = VideoFixationPool()

        pool.add_frame(frame)

        pool.finalize()

        with self.assertRaises(
            InsufficientNegativeCandidates
        ):

            self.sample(pool, frame, 1)

    def test_empty_pool(self):

        pool = VideoFixationPool()

        pool.finalize()

        self.assertTrue(pool.finalized)

        self.assertEqual(pool.total_points, 0)

        self.assertEqual(pool.memory_bytes, 0)

        frame = self.make_frame(
            1, points=[(10, 10)]
        )

        with self.assertRaises(
            InsufficientNegativeCandidates
        ):

            self.sample(pool, frame, 1)

    def test_skipped_annotation_registration(self):

        pool = VideoFixationPool()

        frames = [
            self.make_frame(
                1, missing=True
            ),
            self.make_frame(2),
            self.make_frame(
                3, all_positive=True
            ),
        ]

        for frame in frames:

            self.assertFalse(
                pool.add_frame(frame)
            )

        self.assertEqual(pool.frame_count, 3)

        self.assertEqual(pool.video_count, 0)

        self.assertEqual(pool.total_points, 0)

        pool.finalize()

        self.assertEqual(pool.memory_bytes, 0)

    def test_external_current_video(self):

        pool, _ = self.make_standard_pool()

        pool.finalize()

        external = self.make_frame(
            4, points=[(1, 1)]
        )

        negatives = self.sample(
            pool, external, 10
        )

        self.assertEqual(
            negatives.shape, (10,)
        )

        unique, counts = np.unique(
            negatives,
            return_counts=True,
        )

        multiplicities = dict(
            zip(unique.tolist(), counts.tolist())
        )

        self.assertEqual(
            multiplicities[1010], 2
        )

        self.assertEqual(len(unique), 9)

    def test_invalid_sampling_count(self):

        pool, frames = self.make_standard_pool()

        pool.finalize()

        for count in [
            0, -1, 1.5, True, "2", None
        ]:

            with self.subTest(count=count):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    self.sample(
                        pool, frames[0], count
                    )

    def test_invalid_random_generator(self):

        pool, frames = self.make_standard_pool()

        pool.finalize()

        for rng in [
            None,
            42,
            np.random.RandomState(42),
        ]:

            with self.subTest(rng=type(rng)):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    pool.sample_negatives(
                        frames[0],
                        count=1,
                        rng=rng,
                    )

    def test_invalid_current_fixation(self):

        pool, _ = self.make_standard_pool()

        pool.finalize()

        frames = [
            self.make_frame(
                4, missing=True
            ),
            self.make_frame(5),
            self.make_frame(
                6, all_positive=True
            ),
        ]

        for frame in frames:

            with self.subTest(
                video_id=frame.video_id
            ):

                with self.assertRaises(ValueError):

                    self.sample(
                        pool, frame, 1
                    )

    def test_invalid_frame_type(self):

        pool = VideoFixationPool()

        with self.assertRaises(
            (ValueError, TypeError)
        ):

            pool.add_frame(None)

        pool.finalize()

        with self.assertRaises(
            (ValueError, TypeError)
        ):

            self.sample(pool, None, 1)

    def test_input_preservation(self):

        pool, frames = self.make_standard_pool()

        originals = [
            frame.fixation_map.copy()
            for frame in frames
        ]

        pool.finalize()

        self.sample(
            pool, frames[0], 5
        )

        for frame, original in zip(
            frames, originals
        ):

            np.testing.assert_array_equal(
                frame.fixation_map,
                original,
            )


if __name__ == "__main__":
    unittest.main()
