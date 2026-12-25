
"""Permanent regression tests for shared video motion processing."""

import json
import unittest

from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from evaluation.video.config import load_config
from evaluation.video.contracts import FrameSample

from evaluation.video.motion_contracts import MotionSample

from evaluation.video.motion_processor import (
    SharedMotionProcessor,
    rgb_tensor_to_bgr_uint8,
)

from motion.optical_flow import (
    compute_flow,
    flow_to_tensor,
    warp,
    in_bounds_mask,
)

from scene_detection.histogram_cut import (
    frame_histogram,
    histogram_distance,
    SceneCutDetector,
)


def make_frame(index, rgb, video_id=41):
    return FrameSample(
        video_id=video_id,
        frame_index=index,
        rgb=rgb.clone(),
        original_size=(192, 256),
    ).validate()


def to_tensor(rgb):
    return (
        torch.from_numpy(rgb.copy())
        .permute(2, 0, 1)
        .contiguous()
        .float()
        / 255.0
    )


class TestMotionContracts(unittest.TestCase):

    def setUp(self):

        self.first = MotionSample(
            video_id=41,
            frame_index=1,
            previous_frame_index=None,
            feature_flow=torch.zeros(2, 6, 8),
            evaluation_flow=None,
            is_scene_cut=False,
            should_reset=True,
            histogram_distance=None,
        )

        self.normal = MotionSample(
            video_id=41,
            frame_index=2,
            previous_frame_index=1,
            feature_flow=torch.full(
                (2, 6, 8), -0.25
            ),
            evaluation_flow=torch.full(
                (2, 48, 64), -2.0
            ),
            is_scene_cut=False,
            should_reset=False,
            histogram_distance=0.1,
            motion_ms=1.0,
        )

        self.cut = replace(
            self.normal,
            feature_flow=torch.zeros(2, 6, 8),
            evaluation_flow=None,
            is_scene_cut=True,
            should_reset=True,
            histogram_distance=0.9,
        )

    def test_first_frame_contract(self):
        self.assertIs(self.first.validate(), self.first)
        self.assertTrue(self.first.is_first_frame)
        self.assertFalse(self.first.has_previous_frame)
        self.assertEqual(
            self.first.frame_id,
            "0041_000001",
        )
        self.assertEqual(
            self.first.exclusion_reason,
            "first_frame",
        )

    def test_normal_transition_contract(self):
        self.assertIs(self.normal.validate(), self.normal)
        self.assertTrue(
            self.normal.eligible_for_temporal_metrics
        )
        self.assertIsNone(self.normal.exclusion_reason)

    def test_scene_cut_contract(self):
        self.assertIs(self.cut.validate(), self.cut)
        self.assertFalse(
            self.cut.eligible_for_temporal_metrics
        )
        self.assertEqual(
            self.cut.exclusion_reason,
            "scene_cut",
        )

    def test_signed_displacements(self):
        self.normal.validate()
        self.assertEqual(
            self.normal.evaluation_flow.min().item(),
            -2.0,
        )

    def test_invalid_identities(self):

        invalid = [
            replace(self.normal, video_id=0),
            replace(self.normal, video_id=1001),
            replace(self.normal, frame_index=0),
            replace(
                self.normal,
                previous_frame_index=0,
            ),
            replace(
                self.first,
                previous_frame_index=1,
            ),
        ]

        for sample in invalid:
            with self.subTest(sample=sample.frame_id):
                with self.assertRaises(
                    (ValueError, TypeError)
                ):
                    sample.validate()

    def test_invalid_reset_semantics(self):

        invalid = [
            replace(self.first, is_scene_cut=True),
            replace(self.first, should_reset=False),
            replace(self.normal, should_reset=True),
            replace(self.cut, should_reset=False),
            replace(
                self.first,
                feature_flow=torch.ones(2, 6, 8),
            ),
            replace(
                self.cut,
                evaluation_flow=torch.zeros(2, 48, 64),
            ),
            replace(
                self.normal,
                evaluation_flow=None,
            ),
        ]

        for i, sample in enumerate(invalid):
            with self.subTest(case=i):
                with self.assertRaises(
                    (ValueError, TypeError)
                ):
                    sample.validate()

    def test_invalid_flow_fields(self):

        invalid = [
            replace(
                self.normal,
                feature_flow=torch.zeros(2, 8, 6),
            ),
            replace(
                self.normal,
                evaluation_flow=torch.zeros(2, 64, 48),
            ),
            replace(
                self.normal,
                feature_flow=torch.zeros(
                    2, 6, 8, dtype=torch.float64
                ),
            ),
            replace(
                self.normal,
                feature_flow=torch.full(
                    (2, 6, 8), float("nan")
                ),
            ),
            replace(
                self.normal,
                flow_direction="previous_to_current",
            ),
        ]

        for i, sample in enumerate(invalid):
            with self.subTest(case=i):
                with self.assertRaises(
                    (ValueError, TypeError)
                ):
                    sample.validate()

    def test_invalid_distance_and_latency(self):

        invalid = [
            replace(
                self.first,
                histogram_distance=0.5,
            ),
            replace(
                self.normal,
                histogram_distance=None,
            ),
            replace(
                self.normal,
                histogram_distance=1.5,
            ),
            replace(
                self.normal,
                histogram_distance=float("nan"),
            ),
            replace(self.normal, motion_ms=-1.0),
            replace(
                self.normal,
                motion_ms=float("inf"),
            ),
        ]

        for i, sample in enumerate(invalid):
            with self.subTest(case=i):
                with self.assertRaises(
                    (ValueError, TypeError)
                ):
                    sample.validate()

    def test_frame_correspondence(self):

        frame = make_frame(
            2, torch.zeros(3, 192, 256)
        )

        self.assertIs(
            self.normal.validate_against(frame),
            self.normal,
        )

        with self.assertRaises(ValueError):
            self.normal.validate_against(
                replace(frame, frame_index=3)
            )

        with self.assertRaises(ValueError):
            self.normal.validate_against(
                replace(frame, is_scene_cut=True)
            )


class TestSceneDetector(unittest.TestCase):

    def setUp(self):
        self.red = np.zeros(
            (192, 256, 3), dtype=np.uint8
        )
        self.red[:, :, 2] = 255

        self.blue = np.zeros_like(self.red)
        self.blue[:, :, 0] = 255

    def test_histogram_normalization(self):
        hist = frame_histogram(self.red)
        self.assertEqual(hist.shape, (32, 32))
        self.assertTrue(np.isfinite(hist).all())
        self.assertAlmostEqual(float(hist.sum()), 1.0)

    def test_histogram_distances(self):
        self.assertAlmostEqual(
            histogram_distance(self.red, self.red),
            0.0,
        )
        self.assertAlmostEqual(
            histogram_distance(self.red, self.blue),
            1.0,
        )
        self.assertAlmostEqual(
            histogram_distance(self.red, self.blue),
            histogram_distance(self.blue, self.red),
        )

    def test_online_cut_detection(self):
        detector = SceneCutDetector(0.5)

        self.assertFalse(detector.update(self.red))
        self.assertFalse(detector.update(self.red))
        self.assertTrue(detector.update(self.blue))
        self.assertFalse(detector.update(self.blue))

    def test_strict_threshold(self):
        detector = SceneCutDetector(1.0)
        detector.update(self.red)
        self.assertFalse(detector.update(self.blue))

    def test_detector_reset(self):
        detector = SceneCutDetector(0.5)
        detector.update(self.red)
        detector.update(self.blue)
        detector.reset()

        self.assertIsNone(detector.prev_frame)
        self.assertFalse(detector.update(self.red))


class TestSharedMotionProcessor(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.red = torch.zeros(3, 192, 256)
        cls.red[0] = 1.0

        cls.blue = torch.zeros_like(cls.red)
        cls.blue[2] = 1.0

        rng = np.random.default_rng(42)

        texture = rng.integers(
            0, 256,
            size=(192, 256),
            dtype=np.uint8,
        )

        texture = cv2.GaussianBlur(
            texture, (5, 5), 0.8
        )

        previous_rgb = np.repeat(
            texture[:, :, None], 3, axis=2
        )

        current_rgb = cv2.warpAffine(
            previous_rgb,
            np.float32([
                [1, 0, 8],
                [0, 1, 4],
            ]),
            (256, 192),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

        cls.previous = make_frame(
            1, to_tensor(previous_rgb)
        )

        cls.current = make_frame(
            2, to_tensor(current_rgb)
        )

        processor = SharedMotionProcessor()
        processor.process(cls.previous)

        _, cls.moving_motion = processor.process(
            cls.current
        )

        cls.dense_flow = compute_flow(
            rgb_tensor_to_bgr_uint8(cls.current.rgb),
            rgb_tensor_to_bgr_uint8(cls.previous.rgb),
        )

    def setUp(self):
        self.processor = SharedMotionProcessor()

    def test_rgb_conversion(self):

        rng = np.random.default_rng(42)

        rgb = rng.integers(
            0, 256,
            size=(192, 256, 3),
            dtype=np.uint8,
        )

        tensor = to_tensor(rgb)
        bgr = rgb_tensor_to_bgr_uint8(tensor)

        self.assertEqual(bgr.dtype, np.uint8)
        self.assertEqual(bgr.shape, (192, 256, 3))
        self.assertTrue(bgr.flags.c_contiguous)

        self.assertTrue(np.array_equal(
            bgr,
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        ))

        self.assertTrue(torch.equal(
            tensor, to_tensor(rgb)
        ))

    def test_invalid_rgb_conversion(self):

        invalid = [
            torch.zeros(3, 48, 64),
            torch.zeros(
                3, 192, 256, dtype=torch.float64
            ),
            torch.full((3, 192, 256), -1.0),
            torch.full((3, 192, 256), 2.0),
            torch.full(
                (3, 192, 256), float("nan")
            ),
        ]

        for i, rgb in enumerate(invalid):
            with self.subTest(case=i):
                with self.assertRaises(
                    (ValueError, TypeError)
                ):
                    rgb_tensor_to_bgr_uint8(rgb)

    def test_first_frame(self):

        frame = make_frame(1, self.red)

        updated, motion = self.processor.process(frame)

        self.assertTrue(motion.should_reset)
        self.assertFalse(motion.is_scene_cut)
        self.assertIsNone(motion.evaluation_flow)
        self.assertIsNone(motion.histogram_distance)
        self.assertEqual(
            torch.count_nonzero(
                motion.feature_flow
            ).item(),
            0,
        )
        motion.validate_against(updated)

    def test_normal_transition(self):

        self.processor.process(make_frame(1, self.red))

        _, motion = self.processor.process(
            make_frame(2, self.red)
        )

        self.assertFalse(motion.should_reset)
        self.assertFalse(motion.is_scene_cut)
        self.assertTrue(motion.has_evaluation_flow)
        self.assertEqual(
            motion.feature_flow.shape,
            (2, 6, 8),
        )
        self.assertEqual(
            motion.evaluation_flow.shape,
            (2, 48, 64),
        )

    def test_scene_cut(self):

        self.processor.process(make_frame(1, self.red))

        updated, motion = self.processor.process(
            make_frame(2, self.blue)
        )

        self.assertTrue(updated.is_scene_cut)
        self.assertTrue(motion.is_scene_cut)
        self.assertTrue(motion.should_reset)
        self.assertIsNone(motion.evaluation_flow)
        self.assertAlmostEqual(
            motion.histogram_distance, 1.0
        )

    def test_post_cut_transition(self):

        self.processor.process(make_frame(1, self.red))
        self.processor.process(make_frame(2, self.blue))

        _, motion = self.processor.process(
            make_frame(3, self.blue)
        )

        self.assertFalse(motion.is_scene_cut)
        self.assertFalse(motion.should_reset)
        self.assertTrue(motion.has_evaluation_flow)

    def test_video_boundary(self):

        self.processor.process(make_frame(1, self.red))
        self.processor.process(make_frame(2, self.blue))

        _, motion = self.processor.process(
            make_frame(1, self.red, video_id=42)
        )

        self.assertFalse(motion.is_scene_cut)
        self.assertTrue(motion.should_reset)
        self.assertIsNone(motion.histogram_distance)
        self.assertIsNone(motion.evaluation_flow)
        self.assertEqual(
            self.processor.detector.last_distance,
            0.0,
        )

    def test_flow_computation_count(self):

        sequence = [
            make_frame(1, self.red),
            make_frame(2, self.red),
            make_frame(3, self.blue),
            make_frame(4, self.blue),
            make_frame(1, self.red, video_id=42),
            make_frame(2, self.red, video_id=42),
        ]

        expected = [0, 1, 1, 2, 2, 3]

        with patch(
            "evaluation.video.motion_processor.compute_flow",
            wraps=compute_flow,
        ) as mocked:

            for frame, count in zip(sequence, expected):
                self.processor.process(frame)
                self.assertEqual(
                    mocked.call_count, count
                )

    def test_input_preservation(self):

        self.processor.process(make_frame(1, self.red))

        frame = make_frame(2, self.blue)
        original = frame.rgb.clone()

        updated, _ = self.processor.process(frame)

        self.assertIsNot(updated, frame)
        self.assertFalse(frame.is_scene_cut)
        self.assertTrue(updated.is_scene_cut)
        self.assertTrue(torch.equal(frame.rgb, original))

    def test_invalid_initial_frame(self):
        with self.assertRaises(ValueError):
            self.processor.process(
                make_frame(2, self.red)
            )

    def test_invalid_sequence(self):

        self.processor.process(make_frame(1, self.red))
        self.processor.process(make_frame(2, self.red))

        invalid = [
            make_frame(2, self.red),
            make_frame(4, self.red),
            make_frame(1, self.red),
            make_frame(2, self.red, video_id=42),
            replace(
                make_frame(3, self.red),
                is_scene_cut=True,
            ),
        ]

        for i, frame in enumerate(invalid):
            with self.subTest(case=i):
                with self.assertRaises(ValueError):
                    self.processor.process(frame)

        self.assertEqual(
            self.processor.previous_frame_index, 2
        )

    def test_complete_reset(self):

        self.processor.process(make_frame(1, self.red))
        self.processor.process(make_frame(2, self.blue))

        self.processor.reset()

        self.assertIsNone(
            self.processor.previous_video_id
        )
        self.assertIsNone(
            self.processor.previous_frame_index
        )
        self.assertIsNone(self.processor.previous_bgr)
        self.assertIsNone(
            self.processor.detector.prev_frame
        )
        self.assertEqual(
            self.processor.detector.last_distance,
            0.0,
        )

    def test_failure_recovery(self):

        self.processor.process(make_frame(1, self.red))

        saved = self.processor.previous_bgr.copy()

        next_frame = make_frame(2, self.red)

        with patch(
            "evaluation.video.motion_processor.compute_flow",
            side_effect=RuntimeError("Simulated failure"),
        ):
            with self.assertRaises(RuntimeError):
                self.processor.process(next_frame)

        self.assertEqual(
            self.processor.previous_frame_index, 1
        )

        self.assertTrue(np.array_equal(
            self.processor.previous_bgr, saved
        ))

        self.assertTrue(np.array_equal(
            self.processor.detector.prev_frame, saved
        ))

        self.assertEqual(
            self.processor.detector.last_distance, 0.0
        )

        _, motion = self.processor.process(next_frame)

        self.assertEqual(motion.frame_index, 2)

    def test_independent_processor_state(self):

        other = SharedMotionProcessor()

        self.processor.process(make_frame(1, self.red))

        other.process(
            make_frame(1, self.blue, video_id=42)
        )

        _, a = self.processor.process(
            make_frame(2, self.red)
        )

        _, b = other.process(
            make_frame(2, self.blue, video_id=42)
        )

        self.assertFalse(a.is_scene_cut)
        self.assertFalse(b.is_scene_cut)

        self.processor.reset()

        self.assertEqual(other.previous_video_id, 42)
        self.assertEqual(other.previous_frame_index, 2)

    def test_reproducibility(self):

        def run():
            processor = SharedMotionProcessor()
            processor.process(self.previous)
            return processor.process(self.current)[1]

        a = run()
        b = run()

        self.assertEqual(
            a.histogram_distance,
            b.histogram_distance,
        )

        self.assertTrue(torch.equal(
            a.feature_flow, b.feature_flow
        ))

        self.assertTrue(torch.equal(
            a.evaluation_flow, b.evaluation_flow
        ))

    def test_dense_flow_direction(self):

        interior = self.dense_flow[32:-32, 32:-32]

        dx = float(np.median(interior[:, :, 0]))
        dy = float(np.median(interior[:, :, 1]))

        self.assertAlmostEqual(dx, -8.0, delta=1.0)
        self.assertAlmostEqual(dy, -4.0, delta=1.0)

    def test_upstream_flow_agreement(self):

        feature = flow_to_tensor(
            self.dense_flow, 6, 8
        )[0]

        evaluation = flow_to_tensor(
            self.dense_flow, 48, 64
        )[0]

        self.assertTrue(torch.equal(
            feature,
            self.moving_motion.feature_flow,
        ))

        self.assertTrue(torch.equal(
            evaluation,
            self.moving_motion.evaluation_flow,
        ))

    def test_exact_displacement_scaling(self):

        dense = np.zeros(
            (192, 256, 2), dtype=np.float32
        )

        dense[:, :, 0] = -8.0
        dense[:, :, 1] = -4.0

        feature = flow_to_tensor(dense, 6, 8)
        evaluation = flow_to_tensor(dense, 48, 64)

        self.assertEqual(
            feature.shape, (1, 2, 6, 8)
        )

        self.assertEqual(
            evaluation.shape, (1, 2, 48, 64)
        )

        self.assertTrue(
            torch.all(feature[:, 0] == -0.25)
        )

        self.assertTrue(
            torch.all(feature[:, 1] == -0.125)
        )

        self.assertTrue(
            torch.all(evaluation[:, 0] == -2.0)
        )

        self.assertTrue(
            torch.all(evaluation[:, 1] == -1.0)
        )

    def test_estimated_displacement_scaling(self):

        feature = self.moving_motion.feature_flow
        evaluation = self.moving_motion.evaluation_flow

        self.assertAlmostEqual(
            feature[0, 1:-1, 1:-1].median().item(),
            -0.25,
            delta=0.05,
        )

        self.assertAlmostEqual(
            feature[1, 1:-1, 1:-1].median().item(),
            -0.125,
            delta=0.05,
        )

        self.assertAlmostEqual(
            evaluation[0, 8:-8, 8:-8].median().item(),
            -2.0,
            delta=0.25,
        )

        self.assertAlmostEqual(
            evaluation[1, 8:-8, 8:-8].median().item(),
            -1.0,
            delta=0.25,
        )

    def test_motion_compensation(self):

        flow = (
            torch.from_numpy(self.dense_flow)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .contiguous()
        )

        previous = self.previous.rgb.unsqueeze(0)
        current = self.current.rgb.unsqueeze(0)

        warped = warp(previous, flow)

        mask = in_bounds_mask(flow).bool()

        interior = torch.zeros_like(mask)
        interior[:, :, 32:-32, 32:-32] = True

        mask = (mask & interior).expand_as(current)

        raw = (
            current - previous
        ).abs()[mask].mean().item()

        compensated = (
            current - warped
        ).abs()[mask].mean().item()

        self.assertGreater(raw, 0)
        self.assertLess(compensated, raw)

    def test_invalid_dense_flow(self):

        invalid = [
            np.zeros((48, 64, 2), dtype=np.float32),
            np.zeros((192, 256, 2), dtype=np.float64),
            np.full(
                (192, 256, 2),
                np.nan,
                dtype=np.float32,
            ),
        ]

        self.processor.process(make_frame(1, self.red))

        for i, dense in enumerate(invalid):

            with self.subTest(case=i):

                with patch(
                    "evaluation.video.motion_processor.compute_flow",
                    return_value=dense,
                ):
                    with self.assertRaises(ValueError):
                        self.processor.process(
                            make_frame(2, self.red)
                        )

                self.assertEqual(
                    self.processor.previous_frame_index,
                    1,
                )

    def test_invalid_threshold(self):

        for threshold in [
            0, -0.5, 1.5, True, float("nan")
        ]:
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    SharedMotionProcessor(threshold)

    def test_from_config(self):

        config = load_config(check_weights=False)

        processor = SharedMotionProcessor.from_config(
            config
        )

        self.assertEqual(
            processor.scene_threshold,
            config["motion"]["scene_detection"]["threshold"],
        )

    def test_metadata_serialization(self):

        metadata = self.processor.metadata()

        json.dumps(metadata)

        self.assertEqual(
            metadata["flow_direction"],
            "current_to_previous",
        )

        self.assertEqual(
            metadata["feature_flow_resolution"],
            [6, 8],
        )

        self.assertEqual(
            metadata["evaluation_flow_resolution"],
            [48, 64],
        )

        self.assertFalse(
            metadata["compute_flow_across_cuts"]
        )

        self.assertFalse(
            metadata["compute_flow_across_videos"]
        )

    def test_motion_latency(self):
        self.assertGreaterEqual(
            self.moving_motion.motion_ms,
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
