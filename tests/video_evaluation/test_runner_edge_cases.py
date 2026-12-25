"""Regression tests for evaluation runner edge cases."""

import unittest

import test_runner

from evaluation.video.runner import run_evaluation

from evaluation.video.aggregation_integration import (
    AGGREGATION_TABLE_SCHEMAS,
)


class TestRunnerEdgeCases(unittest.TestCase):

    def setUp(self):

        self.fixture = test_runner.TestEvaluationRunner()

        self.fixture.setUp()

        self.config = self.fixture.config

        self.models = self.fixture.models

    def execute(self, **kwargs):

        return run_evaluation(
            self.config,
            frame_source_factory=self.fixture.frame_source,
            models=self.models,
            **kwargs,
        )

    def test_single_frame_videos(self):

        self.config["dataset"]["max_frames_per_video"] = 1

        def source():

            for frame in self.fixture.frame_source():

                if frame.frame_index == 1:

                    yield frame

        run = run_evaluation(
            self.config,
            frame_source_factory=source,
            models=self.models,
        )

        self.assertEqual(
            run.evaluation.progress.total_frames, 2
        )

        self.assertEqual(
            len(run.evaluation.frame_records), 4
        )

        self.assertEqual(
            len(run.evaluation.transition_records), 0
        )

        self.assertTrue(
            run.aggregation.temporal_per_video.empty
        )

        self.assertTrue(
            run.aggregation.temporal_summary.empty
        )

        for name, columns in AGGREGATION_TABLE_SCHEMAS.items():

            with self.subTest(table=name):

                self.assertEqual(
                    list(
                        getattr(
                            run.aggregation, name
                        ).columns
                    ),
                    list(columns),
                )

    def test_temporal_metrics_disabled(self):

        self.config["metrics"]["temporal"]["enabled"] = False

        run = self.execute()

        self.assertEqual(
            len(run.evaluation.frame_records), 16
        )

        self.assertEqual(
            len(run.evaluation.transition_records), 0
        )

        self.assertTrue(
            run.aggregation.temporal_summary.empty
        )

        self.assertFalse(
            run.aggregation.frame_summary.empty
        )

    def test_single_model(self):

        self.config["models"]["spatial_temporal"][
            "enabled"
        ] = False

        self.models = {
            "spatial_salicon": self.models[
                "spatial_salicon"
            ]
        }

        run = self.execute()

        self.assertEqual(
            len(run.evaluation.frame_records), 8
        )

        self.assertEqual(
            len(run.evaluation.transition_records), 6
        )

        self.assertTrue(
            run.aggregation.frame_comparison.empty
        )

        self.assertTrue(
            run.aggregation.temporal_comparison.empty
        )

    def test_comparisons_disabled(self):

        run = self.execute(
            comparison_pairs=[]
        )

        for name in (
            "frame_comparison",
            "frame_comparison_coverage",
            "temporal_comparison",
            "temporal_comparison_coverage",
        ):

            with self.subTest(table=name):

                self.assertTrue(
                    getattr(run.aggregation, name).empty
                )

        self.assertFalse(
            run.aggregation.frame_summary.empty
        )

    def test_explicit_reverse_comparison(self):

        pairs = [
            ("spatial_temporal", "spatial_salicon")
        ]

        run = self.execute(
            comparison_pairs=pairs
        )

        self.assertEqual(
            run.runtime_metadata["comparison_pairs"],
            [
                ["spatial_temporal", "spatial_salicon"]
            ],
        )

        self.assertFalse(
            run.aggregation.frame_comparison.empty
        )

        self.assertFalse(
            run.aggregation.temporal_comparison.empty
        )

    def test_invalid_comparison_rejected_early(self):

        with self.assertRaises(ValueError):

            self.execute(
                comparison_pairs=[
                    ("unknown_model", "spatial_salicon")
                ]
            )

        self.assertEqual(
            self.fixture.source_calls, 0
        )

    def test_fixation_pool_coverage_mismatch(self):

        calls = 0

        def inconsistent_source():

            nonlocal calls

            calls += 1

            for frame in self.fixture.frame_source():

                if calls == 2 and frame.frame_index == 4:

                    continue

                yield frame

        with self.assertRaises(ValueError):

            run_evaluation(
                self.config,
                frame_source_factory=inconsistent_source,
                models=self.models,
            )


if __name__ == "__main__":

    unittest.main()
