"""Regression tests for periodic recurrent-state resets."""

import json
import tempfile
import unittest

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch

from evaluation.video.config import load_config
from evaluation.video.contracts import FrameSample
from evaluation.video.reset_policy import (
    RecurrentResetPolicy,
    validate_reset_interval,
)
from evaluation.video.runner_contracts import RunnerSettings
from evaluation.video.model_factory import create_enabled_models
from evaluation.video.motion_processor import SharedMotionProcessor
from evaluation.video.inference_engine import ContinuousInferenceEngine
from evaluation.video.runner import run_evaluation
from evaluation.video.output import save_evaluation_run


class TestResetPolicy(unittest.TestCase):

    def simulate(self, interval, videos):

        policy = RecurrentResetPolicy(interval)
        events = []

        for video_id, length, cuts in videos:

            for index in range(1, length + 1):

                frame = SimpleNamespace(
                    video_id=video_id,
                    frame_index=index,
                    is_first_frame=index == 1,
                    is_scene_cut=index in cuts,
                )

                reason = policy.reason(frame)

                if reason is not None:
                    events.append(
                        (video_id, index, reason)
                    )

                policy.observe(frame, reason)

        return events, policy.metadata()

    def test_valid_intervals(self):

        for value in (None, 1, 8, 16, 32, 64, 128):
            with self.subTest(value=value):
                self.assertEqual(
                    validate_reset_interval(value),
                    value,
                )

    def test_invalid_intervals(self):

        for value in (0, -1, True, False, 16.0, "16", [], {}):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_reset_interval(value)

    def test_legacy_configuration(self):

        config = load_config()
        config["inference"].pop("reset_every_frames", None)

        self.assertIsNone(
            RunnerSettings.from_config(
                config
            ).reset_every_frames
        )

    def test_continuous_mode(self):

        events, metadata = self.simulate(
            None, [(601, 100, ())]
        )

        self.assertEqual(
            events, [(601, 1, "video_start")]
        )

        self.assertEqual(metadata["periodic_resets"], 0)

    def test_k16(self):

        _, metadata = self.simulate(
            16, [(601, 50, ())]
        )

        self.assertEqual(
            metadata["periodic_reset_frames"],
            {601: [17, 33, 49]},
        )

    def test_k32(self):

        _, metadata = self.simulate(
            32, [(601, 100, ())]
        )

        self.assertEqual(
            metadata["periodic_reset_frames"],
            {601: [33, 65, 97]},
        )

    def test_scene_cut_restarts_schedule(self):

        events, metadata = self.simulate(
            16, [(601, 50, (10, 35))]
        )

        self.assertEqual(
            events,
            [
                (601, 1, "video_start"),
                (601, 10, "scene_cut"),
                (601, 26, "periodic"),
                (601, 35, "scene_cut"),
            ],
        )

        self.assertEqual(metadata["scene_cut_resets"], 2)
        self.assertEqual(metadata["periodic_resets"], 1)

    def test_scene_cut_priority(self):

        _, metadata = self.simulate(
            16, [(601, 35, (17,))]
        )

        self.assertEqual(
            metadata["periodic_reset_frames"],
            {601: [33]},
        )

    def test_video_boundary(self):

        _, metadata = self.simulate(
            16,
            [
                (601, 20, ()),
                (602, 20, ()),
            ],
        )

        self.assertEqual(
            metadata["periodic_reset_frames"],
            {601: [17], 602: [17]},
        )

        self.assertEqual(metadata["video_start_resets"], 2)

    def test_k1(self):

        _, metadata = self.simulate(
            1, [(601, 5, ())]
        )

        self.assertEqual(
            metadata["periodic_reset_frames"],
            {601: [2, 3, 4, 5]},
        )

    def test_short_video(self):

        _, metadata = self.simulate(
            32, [(601, 10, ())]
        )

        self.assertEqual(metadata["periodic_resets"], 0)

    def test_policy_reset_clears_counters(self):

        policy = RecurrentResetPolicy(1)

        for index in (1, 2):

            frame = SimpleNamespace(
                video_id=601,
                frame_index=index,
                is_first_frame=index == 1,
                is_scene_cut=False,
            )

            policy.observe(frame, policy.reason(frame))

        policy.reset()

        metadata = policy.metadata()

        self.assertEqual(metadata["total_resets"], 0)
        self.assertEqual(metadata["periodic_reset_frames"], {})
        self.assertEqual(policy.frames_since_reset, 0)


class TestPeriodicResetIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(4)

        cls.addClassCleanup(
            torch.set_num_threads,
            cls.previous_threads,
        )

        cls.config = load_config(
            "configs/video_evaluation_official_seed0.yaml",
            check_weights=False,
        )

        cls.config["inference"]["device"] = "cpu"
        cls.config["dataset"]["max_videos"] = 2
        cls.config["dataset"]["max_frames_per_video"] = 8

        for model in cls.config["models"].values():

            if model["enabled"]:

                if not Path(model["weights"]).is_file():
                    raise unittest.SkipTest(
                        "Trained checkpoint unavailable."
                    )

        cls.models = create_enabled_models(cls.config)

        cls.spatial_name = next(
            name for name, model in cls.models.items()
            if not model.stateful
        )

        cls.temporal_name = next(
            name for name, model in cls.models.items()
            if model.stateful
        )

    def make_frames(self):

        red = torch.zeros(3, 192, 256)
        red[0] = 1

        green = torch.zeros(3, 192, 256)
        green[1] = 1

        target = torch.linspace(
            0, 1, 192 * 256
        ).reshape(1, 192, 256)

        for video_id in (601, 602):

            for index in range(1, 9):

                rgb = (
                    green
                    if video_id == 601 and index >= 4
                    else red
                )

                yield FrameSample(
                    video_id=video_id,
                    frame_index=index,
                    rgb=rgb.clone(),
                    original_size=(192, 256),
                    saliency=target.clone(),
                )

    def config_for(self, interval):

        config = deepcopy(self.config)

        config["inference"]["reset_every_frames"] = interval

        return config

    def execute(self, interval):

        config = self.config_for(interval)

        engine = ContinuousInferenceEngine(
            settings=RunnerSettings.from_config(config),
            models=self.models,
            motion_processor=SharedMotionProcessor.from_config(
                config
            ),
        )

        steps = list(engine.iterate(self.make_frames()))

        return steps, engine.metadata()["recurrent_reset"]

    def test_scene_cut_and_periodic_reset(self):

        steps, metadata = self.execute(3)

        observed = [
            (
                step.frame.video_id,
                step.frame.frame_index,
                step.recurrent_reset_reason,
            )
            for step in steps
            if step.recurrent_reset_reason is not None
        ]

        self.assertEqual(
            observed,
            [
                (601, 1, "video_start"),
                (601, 4, "scene_cut"),
                (601, 7, "periodic"),
                (602, 1, "video_start"),
                (602, 4, "periodic"),
                (602, 7, "periodic"),
            ],
        )

        self.assertEqual(metadata["scene_cut_resets"], 1)
        self.assertEqual(metadata["periodic_resets"], 3)
        self.assertEqual(metadata["video_start_resets"], 2)

    def test_periodic_transitions_preserved(self):

        steps, _ = self.execute(3)

        for step in steps:

            if step.recurrent_reset_reason == "periodic":

                self.assertFalse(step.frame.is_scene_cut)
                self.assertFalse(step.motion.should_reset)

                self.assertTrue(
                    step.motion.eligible_for_temporal_metrics
                )

                self.assertTrue(step.has_previous_frame)

                self.assertIsNotNone(
                    step.motion.evaluation_flow
                )

    def test_spatial_predictions_unchanged(self):

        continuous, _ = self.execute(None)
        periodic, _ = self.execute(3)

        for first, second in zip(continuous, periodic):

            self.assertTrue(
                torch.equal(
                    first.predictions[
                        self.spatial_name
                    ].prediction,
                    second.predictions[
                        self.spatial_name
                    ].prediction,
                )
            )

    def test_fresh_recurrent_prediction(self):

        steps, _ = self.execute(3)

        fresh = {}

        for step in steps:

            key = step.frame.video_id

            prediction = step.predictions[
                self.temporal_name
            ].prediction

            if step.recurrent_reset_reason in (
                "video_start", "scene_cut"
            ):

                fresh[key] = prediction

            elif step.recurrent_reset_reason == "periodic":

                self.assertTrue(
                    torch.allclose(
                        prediction,
                        fresh[key],
                        atol=1e-6,
                        rtol=0,
                    )
                )

    def test_runner_and_saved_metadata(self):

        config = self.config_for(3)

        run = run_evaluation(
            config,
            frame_source_factory=self.make_frames,
            models=self.models,
        )

        metadata = run.runtime_metadata["recurrent_reset"]

        self.assertEqual(metadata["periodic_resets"], 3)

        self.assertEqual(
            len(run.evaluation.frame_records), 32
        )

        self.assertEqual(
            len(run.evaluation.transition_records), 28
        )

        periodic_frames = {(601, 7), (602, 4), (602, 7)}

        matched = [
            record
            for record in run.evaluation.transition_records
            if (
                record["video_id"],
                record["current_frame_index"],
            ) in periodic_frames
        ]

        self.assertEqual(len(matched), 6)

        for record in matched:

            self.assertEqual(
                record["temporal_status"], "valid"
            )

        with tempfile.TemporaryDirectory() as directory:

            save_evaluation_run(
                run,
                config,
                run_id="periodic_reset_test",
                output_root=directory,
            )

            path = (
                Path(directory)
                / "periodic_reset_test"
                / "run_metadata.json"
            )

            saved = json.loads(path.read_text())

            reset = saved["runtime"]["recurrent_reset"]

            self.assertEqual(
                reset["reset_every_frames"], 3
            )

            self.assertEqual(
                reset["periodic_reset_frames"],
                {"601": [7], "602": [4, 7]},
            )


if __name__ == "__main__":
    unittest.main()
