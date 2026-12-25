"""Regression tests for the official three-seed protocol."""

import unittest

from copy import deepcopy
from pathlib import Path

import yaml

from evaluation.video.config import (
    validate_config,
)

from evaluation.video.runner_contracts import (
    RunnerSettings,
)

from evaluation.video.output import (
    validate_output_settings,
)


ROOT = Path(__file__).resolve().parents[2]


class TestOfficialConfigurations(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.configs = {}

        for seed in range(3):

            path = ROOT / (
                f"configs/video_evaluation_official_seed{seed}.yaml"
            )

            cls.configs[seed] = yaml.safe_load(
                path.read_text(encoding="utf-8")
            )

    def test_configuration_validation(self):

        for seed, config in self.configs.items():

            with self.subTest(seed=seed):

                validate_config(
                    config,
                    check_weights=False,
                )

                validate_output_settings(
                    config["output"]
                )

    def test_official_validation_split(self):

        for seed, config in self.configs.items():

            with self.subTest(seed=seed):

                settings = RunnerSettings.from_config(
                    config
                )

                self.assertEqual(
                    settings.video_ids,
                    tuple(range(601, 701)),
                )

    def test_unrestricted_frame_coverage(self):

        for seed, config in self.configs.items():

            with self.subTest(seed=seed):

                dataset = config["dataset"]

                self.assertEqual(
                    dataset["frame_stride"], 1
                )

                self.assertIsNone(
                    dataset["max_videos"]
                )

                self.assertIsNone(
                    dataset["max_frames_per_video"]
                )

    def test_model_pair(self):

        for seed, config in self.configs.items():

            with self.subTest(seed=seed):

                settings = RunnerSettings.from_config(
                    config
                )

                self.assertEqual(
                    settings.model_names,
                    (
                        "spatial_salicon",
                        "spatial_temporal",
                    ),
                )

    def test_metric_protocol(self):

        for seed, config in self.configs.items():

            with self.subTest(seed=seed):

                settings = RunnerSettings.from_config(
                    config
                )

                self.assertEqual(
                    settings.frame_metric_names,
                    ("cc", "sim", "kl", "mse"),
                )

                self.assertEqual(
                    settings.temporal_metric_names,
                    (
                        "raw_mc_error",
                        "normalized_mc_error",
                    ),
                )

                self.assertFalse(
                    settings.requires_fixation_pool
                )

                self.assertFalse(
                    settings.scene_cut_recovery_enabled
                )

    def test_continuous_inference(self):

        for seed, config in self.configs.items():

            with self.subTest(seed=seed):

                inference = config["inference"]

                self.assertTrue(
                    inference["continuous_video"]
                )

                self.assertTrue(
                    inference["reset_at_video_start"]
                )

                self.assertEqual(
                    inference["batch_size"], 1
                )

                self.assertEqual(
                    inference["precision"], "float32"
                )

    def test_seed_checkpoint_paths(self):

        expected = {
            0: "temporal_spatial_v1.pth",
            1: "temporal_spatial_v1_seed1.pth",
            2: "temporal_spatial_v1_seed2.pth",
        }

        for seed, config in self.configs.items():

            with self.subTest(seed=seed):

                path = config["models"][
                    "spatial_temporal"
                ]["weights"]

                self.assertEqual(
                    path,
                    "checkpoints/temporal_v1/"
                    + expected[seed],
                )

    def test_shared_spatial_checkpoint(self):

        for seed, config in self.configs.items():

            with self.subTest(seed=seed):

                self.assertEqual(
                    config["models"][
                        "spatial_salicon"
                    ]["weights"],
                    "docs/spatial_v1/weights/"
                    "spatial_model_v1.pth",
                )

    def test_cross_seed_protocol_consistency(self):

        def comparable(config):

            result = deepcopy(config)

            result["experiment"].pop("name")

            result["models"][
                "spatial_temporal"
            ].pop("weights")

            return result

        reference = comparable(self.configs[0])

        for seed in (1, 2):

            with self.subTest(seed=seed):

                self.assertEqual(
                    comparable(self.configs[seed]),
                    reference,
                )

    def test_output_protection(self):

        for seed, config in self.configs.items():

            with self.subTest(seed=seed):

                output = config["output"]

                self.assertFalse(
                    output["overwrite_existing"]
                )

                self.assertFalse(
                    output["save_dense_predictions"]
                )

                for field in (
                    "save_per_frame",
                    "save_per_transition",
                    "save_per_video",
                    "save_summary",
                    "save_metadata",
                ):

                    self.assertTrue(output[field])


if __name__ == "__main__":

    unittest.main()
