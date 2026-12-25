"""Regression tests for shared runner configuration."""

import unittest
from copy import deepcopy

from evaluation.video.config import (
    load_config,
    validate_config,
)


class TestRunnerConfig(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.original = load_config()

    def test_valid_runner_configuration(self):
        config = deepcopy(self.original)

        self.assertIs(
            validate_config(config), config
        )

    def test_enabled_temporal_configuration(self):
        config = deepcopy(self.original)

        config["metrics"]["temporal"]["enabled"] = True
        config["metrics"]["scene_cut"]["enabled"] = True

        self.assertIs(
            validate_config(config), config
        )

    def test_missing_motion_section(self):
        config = deepcopy(self.original)
        del config["motion"]

        with self.assertRaises(ValueError):
            validate_config(config)

    def test_invalid_runner_parameters(self):
        cases = [
            ("motion.optical_flow.algorithm", "unknown"),
            ("motion.optical_flow.direction", "previous_to_current"),
            ("motion.optical_flow.precision", "float16"),
            ("motion.optical_flow.feature_height", 7),
            ("motion.optical_flow.feature_width", 9),
            ("motion.optical_flow.evaluation_height", 24),
            ("motion.optical_flow.evaluation_width", 32),
            ("motion.scene_detection.algorithm", "unknown"),
            ("motion.scene_detection.threshold", 0),
            ("motion.scene_detection.threshold", 1.1),
            ("motion.scene_detection.threshold", True),
            ("motion.scene_detection.threshold", float("nan")),
            ("motion.scene_detection.reset_at_video_start", False),
            ("motion.scene_detection.reset_on_detected_cut", False),
            ("metrics.spatial.enabled", False),
            ("metrics.spatial.names", ["cc", "cc"]),
            ("metrics.fixation.enabled", "false"),
            ("metrics.fixation.names", []),
            ("metrics.fixation.names", ["unknown"]),
            ("metrics.fixation.sauc.protocol", "unknown"),
            ("metrics.fixation.sauc.repetitions", 0),
            ("metrics.fixation.sauc.seed", -1),
            ("metrics.fixation.sauc.exclude_same_video", False),
            ("metrics.fixation.sauc.exclude_positive_pixels", False),
            ("metrics.temporal.enabled", 1),
            ("metrics.temporal.names", ["unknown"]),
            ("metrics.temporal.names", []),
            ("metrics.temporal.height", 24),
            ("metrics.temporal.normalization", "unknown"),
            ("metrics.temporal.photometric_threshold", 0),
            ("metrics.temporal.photometric_threshold", float("inf")),
            ("metrics.temporal.normalization_epsilon", 0),
            ("metrics.temporal.min_valid_pixels", 0),
            ("metrics.temporal.min_valid_pixels", 3073),
            ("metrics.temporal.min_valid_pixels", True),
            ("metrics.temporal.exclude_scene_cuts", False),
            ("metrics.temporal.exclude_invalid_transitions", False),
            ("metrics.scene_cut.recovery_tolerances", []),
            ("metrics.scene_cut.recovery_tolerances", [0.05, 0.05]),
            ("metrics.scene_cut.recovery_tolerances", [-0.05]),
            ("metrics.scene_cut.consecutive_matches", 0),
            ("metrics.scene_cut.target_frames", -1),
            ("metrics.scene_cut.normalization_epsilon", 0),
        ]

        for dotted_path, value in cases:
            with self.subTest(
                parameter=dotted_path, value=value
            ):
                config = deepcopy(self.original)

                keys = dotted_path.split(".")
                parent = config

                for key in keys[:-1]:
                    parent = parent[key]

                parent[keys[-1]] = value

                with self.assertRaises(ValueError):
                    validate_config(config)

    def test_configuration_not_mutated(self):
        config = deepcopy(self.original)
        before = deepcopy(config)

        validate_config(config)

        self.assertEqual(config, before)


if __name__ == "__main__":
    unittest.main()
