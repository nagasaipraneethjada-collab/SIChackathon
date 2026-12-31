import unittest
from dataclasses import replace

import numpy as np
import torch

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample,
    TransitionSample,
    MODEL_SIZE,
    TEMPORAL_SIZE
)


class TestFrameSample(unittest.TestCase):

    def setUp(self):

        torch.manual_seed(42)

        fixations = np.zeros(
            (480, 640),
            dtype=np.uint8
        )

        fixations[100, 200] = 1
        fixations[240, 320] = 1
        fixations[350, 450] = 1

        self.frame = FrameSample(
            video_id=41,
            frame_index=1,
            rgb=torch.rand(3, *MODEL_SIZE),
            original_size=(480, 640),
            saliency=torch.rand(1, *MODEL_SIZE),
            fixation_map=fixations,
            timestamp_seconds=0.0
        )

    def test_complete_frame(self):

        frame = self.frame.validate()

        self.assertEqual(
            frame.frame_id, "0041_000001"
        )

        self.assertTrue(frame.has_saliency)
        self.assertTrue(frame.has_fixations)
        self.assertEqual(frame.fixation_count, 3)

    def test_first_frame_reset(self):

        frame = self.frame.validate()

        self.assertTrue(frame.is_first_frame)
        self.assertTrue(frame.should_reset)

    def test_normal_frame(self):

        frame = replace(
            self.frame,
            frame_index=2
        ).validate()

        self.assertFalse(frame.is_first_frame)
        self.assertFalse(frame.should_reset)

    def test_scene_cut(self):

        frame = replace(
            self.frame,
            frame_index=60,
            is_scene_cut=True
        ).validate()

        self.assertFalse(frame.is_first_frame)
        self.assertTrue(frame.should_reset)

    def test_missing_fixations(self):

        frame = replace(
            self.frame,
            fixation_map=None
        ).validate()

        self.assertFalse(
            frame.has_fixation_annotation
        )

        self.assertFalse(frame.has_fixations)
        self.assertIsNone(frame.fixation_count)

    def test_empty_fixations(self):

        frame = replace(
            self.frame,
            fixation_map=np.zeros(
                (480, 640),
                dtype=np.uint8
            )
        ).validate()

        self.assertTrue(
            frame.has_fixation_annotation
        )

        self.assertFalse(frame.has_fixations)
        self.assertEqual(frame.fixation_count, 0)

    def test_missing_saliency(self):

        frame = replace(
            self.frame,
            saliency=None
        ).validate()

        self.assertFalse(frame.has_saliency)

    def test_variable_original_resolution(self):

        frame = replace(
            self.frame,
            original_size=(360, 640),
            fixation_map=np.zeros(
                (360, 640),
                dtype=np.uint8
            )
        ).validate()

        self.assertEqual(
            frame.original_size, (360, 640)
        )

    def test_invalid_frames(self):

        cases = {
            "video_id": {
                "video_id": 1001
            },
            "frame_index": {
                "frame_index": 0
            },
            "rgb_shape": {
                "rgb": torch.rand(3, 224, 224)
            },
            "rgb_dtype": {
                "rgb": self.frame.rgb.double()
            },
            "rgb_range": {
                "rgb": torch.full(
                    (3, *MODEL_SIZE), 2.0
                )
            },
            "rgb_nonfinite": {
                "rgb": torch.full(
                    (3, *MODEL_SIZE), float("nan")
                )
            },
            "saliency_shape": {
                "saliency": torch.rand(*MODEL_SIZE)
            },
            "fixation_shape": {
                "fixation_map": np.zeros(
                    MODEL_SIZE, dtype=np.uint8
                )
            },
            "fixation_values": {
                "fixation_map": np.full(
                    (480, 640), 2, dtype=np.uint8
                )
            },
            "original_size": {
                "original_size": (0, 640)
            },
            "scene_cut": {
                "is_scene_cut": 1
            },
            "negative_timestamp": {
                "timestamp_seconds": -1.0
            },
            "nonfinite_timestamp": {
                "timestamp_seconds": float("inf")
            }
        }

        for name, changes in cases.items():

            with self.subTest(case=name):

                with self.assertRaises(ValueError):

                    replace(
                        self.frame,
                        **changes
                    ).validate()


class TestPredictionSample(unittest.TestCase):

    def setUp(self):

        torch.manual_seed(42)

        self.prediction = PredictionSample(
            model_name="spatial_salicon",
            video_id=41,
            frame_index=1,
            prediction=torch.rand(1, *MODEL_SIZE),
            inference_ms=8.0
        )

        self.frame = FrameSample(
            video_id=41,
            frame_index=1,
            rgb=torch.rand(3, *MODEL_SIZE),
            original_size=(480, 640)
        ).validate()

    def test_valid_prediction(self):

        prediction = self.prediction.validate()

        self.assertEqual(
            prediction.frame_id,
            "0041_000001"
        )

    def test_frame_alignment(self):

        self.assertIs(
            self.prediction.validate_against(
                self.frame
            ),
            self.prediction
        )

    def test_frame_mismatch(self):

        for changes in [
            {"video_id": 42},
            {"frame_index": 2}
        ]:

            with self.subTest(changes=changes):

                frame = replace(
                    self.frame, **changes
                ).validate()

                with self.assertRaises(ValueError):

                    self.prediction.validate_against(
                        frame
                    )

    def test_invalid_predictions(self):

        cases = {
            "empty_model_name": {
                "model_name": ""
            },
            "invalid_video_id": {
                "video_id": 0
            },
            "invalid_frame_index": {
                "frame_index": 0
            },
            "shape": {
                "prediction": torch.rand(
                    *MODEL_SIZE
                )
            },
            "dtype": {
                "prediction":
                    self.prediction.prediction.double()
            },
            "range": {
                "prediction": torch.full(
                    (1, *MODEL_SIZE), 2.0
                )
            },
            "nonfinite": {
                "prediction": torch.full(
                    (1, *MODEL_SIZE), float("nan")
                )
            },
            "negative_latency": {
                "inference_ms": -1.0
            },
            "nonfinite_latency": {
                "inference_ms": float("inf")
            }
        }

        for name, changes in cases.items():

            with self.subTest(case=name):

                with self.assertRaises(ValueError):

                    replace(
                        self.prediction,
                        **changes
                    ).validate()


class TestTransitionSample(unittest.TestCase):

    def setUp(self):

        torch.manual_seed(42)

        self.previous = PredictionSample(
            model_name="spatial_salicon",
            video_id=41,
            frame_index=1,
            prediction=torch.rand(1, *MODEL_SIZE)
        )

        self.current = replace(
            self.previous,
            frame_index=2,
            prediction=torch.rand(1, *MODEL_SIZE)
        )

        self.flow = torch.zeros(
            2, *TEMPORAL_SIZE
        )

        self.flow[0] = -2.0
        self.flow[1] = 1.0

        self.transition = TransitionSample(
            previous=self.previous,
            current=self.current,
            flow=self.flow
        )

    def test_normal_transition(self):

        transition = self.transition.validate()

        self.assertEqual(
            transition.transition_id,
            "0041_000001_000002"
        )

        self.assertEqual(transition.video_id, 41)

        self.assertEqual(
            transition.model_name,
            "spatial_salicon"
        )

        self.assertTrue(
            transition.eligible_for_temporal_metrics
        )

        self.assertIsNone(
            transition.exclusion_reason
        )

    def test_signed_flow(self):

        transition = self.transition.validate()

        self.assertEqual(
            transition.flow.min().item(), -2.0
        )

        self.assertEqual(
            transition.flow.max().item(), 1.0
        )

    def test_scene_cut_exclusion(self):

        transition = replace(
            self.transition,
            is_scene_cut=True
        ).validate()

        self.assertFalse(
            transition.eligible_for_temporal_metrics
        )

        self.assertEqual(
            transition.exclusion_reason,
            "scene_cut"
        )

    def test_missing_flow_exclusion(self):

        transition = replace(
            self.transition,
            flow=None
        ).validate()

        self.assertFalse(transition.has_flow)

        self.assertFalse(
            transition.eligible_for_temporal_metrics
        )

        self.assertEqual(
            transition.exclusion_reason,
            "missing_flow"
        )

    def test_zero_motion(self):

        transition = replace(
            self.transition,
            flow=torch.zeros(2, *TEMPORAL_SIZE)
        ).validate()

        self.assertTrue(transition.has_flow)

        self.assertTrue(
            transition.eligible_for_temporal_metrics
        )

    def test_invalid_transitions(self):

        cases = {
            "cross_video": {
                "current": replace(
                    self.current, video_id=42
                )
            },
            "cross_model": {
                "current": replace(
                    self.current,
                    model_name="temporal_model"
                )
            },
            "nonconsecutive": {
                "current": replace(
                    self.current, frame_index=4
                )
            },
            "duplicate": {
                "current": self.previous
            },
            "reverse_order": {
                "previous": self.current,
                "current": self.previous
            },
            "flow_shape": {
                "flow": torch.zeros(2, 6, 8)
            },
            "flow_dtype": {
                "flow": self.flow.double()
            },
            "flow_nonfinite": {
                "flow": torch.full(
                    (2, *TEMPORAL_SIZE),
                    float("inf")
                )
            },
            "flow_direction": {
                "flow_direction":
                    "previous_to_current"
            },
            "scene_cut_flag": {
                "is_scene_cut": 1
            }
        }

        for name, changes in cases.items():

            with self.subTest(case=name):

                with self.assertRaises(ValueError):

                    replace(
                        self.transition,
                        **changes
                    ).validate()


if __name__ == "__main__":
    unittest.main()
