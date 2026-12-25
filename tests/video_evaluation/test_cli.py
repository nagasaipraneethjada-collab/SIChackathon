"""Regression tests for the video evaluation command line."""

import subprocess
import sys
import tempfile
import unittest

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

CONFIG = ROOT / "configs/video_evaluation.yaml"


class TestEvaluationCLI(unittest.TestCase):

    def execute(self, *args):

        return subprocess.run(
            [
                sys.executable,
                "-m",
                "evaluation.video.cli",
                "--config",
                str(CONFIG),
                *args,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def assert_success(self, result):

        self.assertEqual(
            result.returncode,
            0,
            msg=result.stdout + result.stderr,
        )

    def assert_failure(self, result):

        self.assertNotEqual(
            result.returncode,
            0,
            msg=result.stdout + result.stderr,
        )

    def test_help(self):

        result = self.execute("--help")

        self.assert_success(result)

        for option in (
            "--config",
            "--split",
            "--device",
            "--max-videos",
            "--max-frames-per-video",
            "--models",
            "--dry-run",
            "--run-id",
        ):

            with self.subTest(option=option):

                self.assertIn(
                    option, result.stdout
                )

    def test_default_dry_run(self):

        result = self.execute(
            "--device", "cpu",
            "--dry-run",
        )

        self.assert_success(result)

        self.assertIn(
            "Configuration validation: PASS",
            result.stdout,
        )

        self.assertIn(
            "No inference or output files generated.",
            result.stdout,
        )

    def test_official_split_override(self):

        result = self.execute(
            "--split", "official_validation",
            "--max-videos", "2",
            "--device", "cpu",
            "--dry-run",
        )

        self.assert_success(result)

        self.assertIn(
            "Split: official_validation",
            result.stdout,
        )

        self.assertIn(
            "Videos: [601, 602]",
            result.stdout,
        )

    def test_frame_limit_override(self):

        result = self.execute(
            "--max-videos", "1",
            "--max-frames-per-video", "5",
            "--device", "cpu",
            "--dry-run",
        )

        self.assert_success(result)

        self.assertIn(
            "Videos: [41]",
            result.stdout,
        )

        self.assertIn(
            "Frame limit: 5",
            result.stdout,
        )

    def test_model_selection(self):

        result = self.execute(
            "--models", "spatial_salicon",
            "--device", "cpu",
            "--dry-run",
        )

        self.assert_success(result)

        self.assertIn(
            "Models: ['spatial_salicon']",
            result.stdout,
        )

    def test_comparisons_disabled(self):

        result = self.execute(
            "--no-comparisons",
            "--device", "cpu",
            "--dry-run",
        )

        self.assert_success(result)

        self.assertIn(
            "Comparison pairs: ()",
            result.stdout,
        )

    def test_conflicting_comparison_arguments(self):

        result = self.execute(
            "--compare",
            "spatial_salicon",
            "spatial_temporal",
            "--no-comparisons",
            "--dry-run",
        )

        self.assert_failure(result)

    def test_invalid_video_limit(self):

        result = self.execute(
            "--max-videos", "0",
            "--dry-run",
        )

        self.assert_failure(result)

    def test_invalid_frame_limit(self):

        result = self.execute(
            "--max-frames-per-video", "-1",
            "--dry-run",
        )

        self.assert_failure(result)

    def test_invalid_device(self):

        result = self.execute(
            "--device", "unknown",
            "--dry-run",
        )

        self.assert_failure(result)

    def test_unknown_model(self):

        result = self.execute(
            "--models", "unknown_model",
            "--dry-run",
        )

        self.assert_failure(result)

    def test_duplicate_model_selection(self):

        result = self.execute(
            "--models",
            "spatial_salicon",
            "spatial_salicon",
            "--dry-run",
        )

        self.assert_failure(result)

    def test_invalid_split(self):

        result = self.execute(
            "--split", "unknown_split",
            "--dry-run",
        )

        self.assert_failure(result)

    def test_invalid_run_id(self):

        result = self.execute(
            "--run-id", "../invalid",
            "--dry-run",
        )

        self.assert_failure(result)

    def test_dry_run_creates_no_output(self):

        with tempfile.TemporaryDirectory() as temp:

            output = Path(temp) / "unused_output"

            result = self.execute(
                "--device", "cpu",
                "--output-root", str(output),
                "--run-id", "dry_run_test",
                "--dry-run",
            )

            self.assert_success(result)

            self.assertFalse(output.exists())


if __name__ == "__main__":

    unittest.main()
