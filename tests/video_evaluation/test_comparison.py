"""Regression tests for paired video metric comparisons."""

import unittest
from copy import deepcopy
from io import StringIO

import numpy as np
import pandas as pd

from test_aggregation import make_record, METRICS

from evaluation.video.comparison import (
    get_metric_direction,
    get_metric_preference,
    validate_model_pair,
    validate_comparison_weighting,
    validate_comparison_request,
    match_common_valid_frames,
    compare_frame_weighted,
    compare_video_weighted,
    add_improvement_statistics,
    compare_coverage,
    MATCHED_FRAME_COLUMNS,
    MATCHED_FRAME_DTYPES,
    PAIRED_SUMMARY_COLUMNS,
    PAIRED_SUMMARY_DTYPES,
    IMPROVEMENT_SUMMARY_COLUMNS,
    IMPROVEMENT_SUMMARY_DTYPES,
    COMPARISON_COVERAGE_COLUMNS,
    COMPARISON_COVERAGE_DTYPES,
)


class TestComparison(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cases = [
            (1, 1, 0.8, 0.7),
            (1, 2, 0.9, None),
            (1, 3, None, 0.3),
            (1, 4, 0.5, 0.6),
            (2, 1, 0.6, 0.8),
        ]

        cls.base_records = []

        for video, frame, a, b in cases:

            cls.base_records.append(
                make_record(
                    video, frame, a,
                    model_name="reference",
                )
            )

            cls.base_records.append(
                make_record(
                    video, frame, b,
                    model_name="candidate",
                )
            )

    def setUp(self):
        self.records = deepcopy(
            self.base_records
        )

    def run_comparison(self, function):
        return function(
            self.records,
            "reference",
            "candidate",
            METRICS,
        )

    def test_metric_directions(self):

        for metric in (
            "cc", "sim", "nss",
            "fixation_auc", "sauc",
        ):
            self.assertEqual(
                get_metric_direction(metric), 1
            )

        for metric in ("kl", "mse"):
            self.assertEqual(
                get_metric_direction(metric), -1
            )

    def test_metric_preferences(self):
        self.assertEqual(
            get_metric_preference("cc"),
            "higher_is_better",
        )
        self.assertEqual(
            get_metric_preference("kl"),
            "lower_is_better",
        )

    def test_unknown_metric_rejected(self):
        with self.assertRaises(ValueError):
            get_metric_direction("unknown")

    def test_invalid_model_pair(self):

        for a, b in (
            ("same", "same"),
            ("", "candidate"),
            ("reference", " "),
            (None, "candidate"),
        ):
            with self.subTest(a=a, b=b):
                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    validate_model_pair(a, b)

    def test_invalid_weighting(self):
        with self.assertRaises(ValueError):
            validate_comparison_weighting(
                "unknown"
            )

    def test_comparison_request(self):
        result = validate_comparison_request(
            "reference",
            "candidate",
            METRICS,
            weighting="video_weighted",
        )
        self.assertEqual(
            result["requested_metrics"], METRICS
        )
        self.assertEqual(
            result["weighting"],
            "video_weighted",
        )

    def test_unknown_model_rejected(self):
        with self.assertRaises(ValueError):
            compare_frame_weighted(
                self.records,
                "reference",
                "unknown",
                METRICS,
            )

    def test_duplicate_identity_rejected(self):
        self.records.append(
            deepcopy(self.records[0])
        )
        with self.assertRaises(ValueError):
            self.run_comparison(
                match_common_valid_frames
            )

    def test_matched_schema(self):
        result = self.run_comparison(
            match_common_valid_frames
        )
        self.assertEqual(result.shape, (6, 9))
        self.assertEqual(
            tuple(result.columns),
            MATCHED_FRAME_COLUMNS,
        )

    def test_common_frame_identities(self):
        result = self.run_comparison(
            match_common_valid_frames
        )
        cc = result.loc[
            result["metric"].eq("cc")
        ]

        keys = list(
            cc[
                ["video_id", "frame_index"]
            ].itertuples(
                index=False, name=None
            )
        )

        self.assertEqual(
            keys, [(1, 1), (1, 4), (2, 1)]
        )

    def test_matched_differences(self):
        result = self.run_comparison(
            match_common_valid_frames
        )
        cc = result.loc[
            result["metric"].eq("cc")
        ]

        np.testing.assert_allclose(
            cc["difference"],
            [-0.1, 0.1, 0.2],
            atol=1e-12,
        )

    def test_paired_summary_schema(self):
        result = self.run_comparison(
            compare_frame_weighted
        )
        self.assertEqual(result.shape, (2, 19))
        self.assertEqual(
            tuple(result.columns),
            PAIRED_SUMMARY_COLUMNS,
        )

    def test_frame_weighted_statistics(self):
        result = self.run_comparison(
            compare_frame_weighted
        )
        row = result.set_index("metric").loc["cc"]

        self.assertAlmostEqual(
            row["reference_mean"], 1.9 / 3
        )
        self.assertAlmostEqual(
            row["candidate_mean"], 2.1 / 3
        )
        self.assertAlmostEqual(
            row["difference_mean"], 0.2 / 3
        )
        self.assertAlmostEqual(
            row["difference_std"],
            np.std([-0.1, 0.1, 0.2]),
        )
        self.assertEqual(row["common_frames"], 3)
        self.assertEqual(row["common_videos"], 2)

    def test_video_weighted_statistics(self):
        result = self.run_comparison(
            compare_video_weighted
        )
        row = result.set_index("metric").loc["cc"]

        self.assertAlmostEqual(
            row["reference_mean"], 0.625
        )
        self.assertAlmostEqual(
            row["candidate_mean"], 0.725
        )
        self.assertAlmostEqual(
            row["difference_mean"], 0.1
        )
        self.assertAlmostEqual(
            row["difference_std"], 0.1
        )
        self.assertEqual(row["common_frames"], 3)
        self.assertEqual(row["common_videos"], 2)

    def test_improvement_schema(self):
        summary = self.run_comparison(
            compare_frame_weighted
        )
        result = add_improvement_statistics(
            summary
        )

        self.assertEqual(result.shape, (2, 24))
        self.assertEqual(
            tuple(result.columns),
            IMPROVEMENT_SUMMARY_COLUMNS,
        )

    def test_higher_is_better_improvement(self):
        result = add_improvement_statistics(
            self.run_comparison(
                compare_video_weighted
            )
        )
        row = result.set_index("metric").loc["cc"]

        self.assertAlmostEqual(
            row["absolute_improvement"], 0.1
        )
        self.assertAlmostEqual(
            row["relative_improvement_pct"], 16.0
        )
        self.assertEqual(
            row["performance_status"], "improved"
        )

    def test_lower_is_better_improvement(self):
        result = add_improvement_statistics(
            self.run_comparison(
                compare_video_weighted
            )
        )
        row = result.set_index("metric").loc["kl"]

        self.assertAlmostEqual(
            row["difference_mean"], -0.1
        )
        self.assertAlmostEqual(
            row["absolute_improvement"], 0.1
        )
        self.assertAlmostEqual(
            row["relative_improvement_pct"],
            100 * 0.1 / 0.375,
        )
        self.assertEqual(
            row["performance_status"], "improved"
        )

    def single_frame_improvement(self, a, b):

        records = [
            make_record(
                1, 1, a,
                model_name="reference",
            ),
            make_record(
                1, 1, b,
                model_name="candidate",
            ),
        ]

        summary = compare_frame_weighted(
            records,
            "reference",
            "candidate",
            METRICS,
        )

        return add_improvement_statistics(
            summary
        ).set_index("metric").loc["cc"]

    def test_zero_reference(self):
        row = self.single_frame_improvement(
            0.0, 0.3
        )
        self.assertTrue(
            np.isnan(row["relative_improvement_pct"])
        )
        self.assertEqual(
            row["relative_improvement_status"],
            "zero_reference",
        )
        self.assertAlmostEqual(
            row["absolute_improvement"], 0.3
        )

    def test_negative_reference(self):
        row = self.single_frame_improvement(
            -0.5, -0.2
        )
        self.assertTrue(
            np.isnan(row["relative_improvement_pct"])
        )
        self.assertEqual(
            row["relative_improvement_status"],
            "negative_reference",
        )
        self.assertAlmostEqual(
            row["absolute_improvement"], 0.3
        )

    def test_near_zero_reference(self):
        row = self.single_frame_improvement(
            1e-10, 0.3
        )
        self.assertEqual(
            row["relative_improvement_status"],
            "near_zero_reference",
        )
        self.assertTrue(
            np.isnan(row["relative_improvement_pct"])
        )

    def test_unchanged_performance(self):
        row = self.single_frame_improvement(
            0.5, 0.5
        )
        self.assertEqual(
            row["absolute_improvement"], 0.0
        )
        self.assertEqual(
            row["relative_improvement_pct"], 0.0
        )
        self.assertEqual(
            row["performance_status"], "unchanged"
        )

    def test_degraded_performance(self):
        row = self.single_frame_improvement(
            0.8, 0.6
        )
        self.assertAlmostEqual(
            row["absolute_improvement"], -0.2
        )
        self.assertAlmostEqual(
            row["relative_improvement_pct"], -25.0
        )
        self.assertEqual(
            row["performance_status"], "degraded"
        )

    def test_invalid_improvement_summary(self):
        summary = self.run_comparison(
            compare_frame_weighted
        )
        summary.loc[0, "difference_mean"] = 0.5

        with self.assertRaises(ValueError):
            add_improvement_statistics(summary)

    def test_coverage_schema(self):
        result = self.run_comparison(
            compare_coverage
        )
        self.assertEqual(result.shape, (2, 28))
        self.assertEqual(
            tuple(result.columns),
            COMPARISON_COVERAGE_COLUMNS,
        )

    def test_coverage_counts_and_fractions(self):
        result = self.run_comparison(
            compare_coverage
        )
        row = result.set_index("metric").loc["cc"]

        expected = {
            "reference_valid_frames": 4,
            "candidate_valid_frames": 4,
            "common_valid_frames": 3,
            "valid_union_frames": 5,
            "reference_only_valid_frames": 1,
            "candidate_only_valid_frames": 1,
            "neither_valid_frames": 0,
            "common_valid_videos": 2,
            "common_fraction_reference": 0.75,
            "common_fraction_candidate": 0.75,
            "common_fraction_valid_union": 0.6,
            "common_fraction_supplied_union": 0.6,
        }

        for column, value in expected.items():
            self.assertAlmostEqual(
                row[column], value
            )

        self.assertEqual(
            row["comparison_status"], "partial"
        )

    def test_all_availability_statuses(self):

        cases = [
            ("complete", [0.4, 0.5], [0.6, 0.7]),
            ("partial", [0.4, 0.5], [0.6, None]),
            ("reference_unavailable",
             [None, None], [0.6, 0.7]),
            ("candidate_unavailable",
             [0.4, 0.5], [None, None]),
            ("both_unavailable",
             [None, None], [None, None]),
            ("no_common_support",
             [0.4, None], [None, 0.7]),
        ]

        for status, a, b in cases:

            with self.subTest(status=status):

                records = []

                for index, (av, bv) in enumerate(
                    zip(a, b), start=1
                ):
                    records.extend([
                        make_record(
                            1, index, av,
                            model_name="reference",
                        ),
                        make_record(
                            1, index, bv,
                            model_name="candidate",
                        ),
                    ])

                result = compare_coverage(
                    records,
                    "reference",
                    "candidate",
                    METRICS,
                )

                self.assertTrue(
                    result["comparison_status"]
                    .eq(status).all()
                )

    def test_absent_and_skipped_distinction(self):

        records = [
            make_record(
                1, 1, 0.5,
                model_name="reference",
            ),
            make_record(
                1, 2, 0.6,
                model_name="reference",
            ),
            make_record(
                1, 1, None,
                model_name="candidate",
            ),
        ]

        result = compare_coverage(
            records,
            "reference",
            "candidate",
            METRICS,
        )

        row = result.set_index("metric").loc["cc"]

        self.assertEqual(
            row["candidate_absent_frames"], 1
        )
        self.assertEqual(
            row["candidate_skipped_frames"], 1
        )

    def test_unavailable_comparison(self):

        records = [
            make_record(
                1, 1, 0.5,
                model_name="reference",
            ),
            make_record(
                1, 1, None,
                model_name="candidate",
            ),
        ]

        for function in (
            compare_frame_weighted,
            compare_video_weighted,
        ):

            result = add_improvement_statistics(
                function(
                    records,
                    "reference",
                    "candidate",
                    METRICS,
                )
            )

            self.assertTrue(
                result["common_frames"].eq(0).all()
            )
            self.assertTrue(
                result["reference_mean"].isna().all()
            )
            self.assertTrue(
                result["absolute_improvement"]
                .isna().all()
            )
            self.assertTrue(
                result["performance_status"]
                .eq("unavailable").all()
            )

    def test_reversed_comparison(self):

        forward = self.run_comparison(
            compare_video_weighted
        )

        reverse = compare_video_weighted(
            self.records,
            "candidate",
            "reference",
            METRICS,
        )

        np.testing.assert_allclose(
            forward["difference_mean"],
            -reverse["difference_mean"],
            atol=1e-12,
        )

        np.testing.assert_array_equal(
            forward["common_frames"],
            reverse["common_frames"],
        )

    def test_unrelated_model_isolation(self):

        extra = make_record(
            1, 1, -0.5,
            model_name="other",
        )

        for function in (
            match_common_valid_frames,
            compare_frame_weighted,
            compare_video_weighted,
            compare_coverage,
        ):

            a = self.run_comparison(function)

            b = function(
                self.records + [extra],
                "reference",
                "candidate",
                METRICS,
            )

            pd.testing.assert_frame_equal(a, b)

    def test_input_order_independence(self):

        for function in (
            match_common_valid_frames,
            compare_frame_weighted,
            compare_video_weighted,
            compare_coverage,
        ):

            a = self.run_comparison(function)

            b = function(
                list(reversed(self.records)),
                "reference",
                "candidate",
                METRICS,
            )

            pd.testing.assert_frame_equal(
                a, b,
                check_exact=False,
                rtol=1e-12,
                atol=1e-15,
            )

    def test_coverage_summary_reconciliation(self):

        coverage = self.run_comparison(
            compare_coverage
        )

        for function in (
            compare_frame_weighted,
            compare_video_weighted,
        ):

            result = self.run_comparison(
                function
            )

            np.testing.assert_array_equal(
                result["common_frames"],
                coverage["common_valid_frames"],
            )

            np.testing.assert_array_equal(
                result["common_videos"],
                coverage["common_valid_videos"],
            )

    def test_csv_round_trip(self):

        matched = self.run_comparison(
            match_common_valid_frames
        )

        summary = self.run_comparison(
            compare_frame_weighted
        )

        improvement = add_improvement_statistics(
            summary
        )

        coverage = self.run_comparison(
            compare_coverage
        )

        reports = [
            (matched, MATCHED_FRAME_DTYPES),
            (summary, PAIRED_SUMMARY_DTYPES),
            (improvement, IMPROVEMENT_SUMMARY_DTYPES),
            (coverage, COMPARISON_COVERAGE_DTYPES),
        ]

        for report, dtypes in reports:

            with self.subTest(
                columns=len(report.columns)
            ):

                buffer = StringIO()

                report.to_csv(
                    buffer,
                    index=False,
                    na_rep="",
                )

                buffer.seek(0)

                restored = pd.read_csv(
                    buffer,
                    dtype=dict(dtypes),
                )

                pd.testing.assert_frame_equal(
                    restored,
                    report,
                    check_exact=False,
                    rtol=1e-12,
                    atol=1e-15,
                )

    def test_input_preservation(self):

        original = deepcopy(self.records)

        for function in (
            match_common_valid_frames,
            compare_frame_weighted,
            compare_video_weighted,
            compare_coverage,
        ):
            self.run_comparison(function)

        self.assertEqual(
            self.records, original
        )

        summary = self.run_comparison(
            compare_frame_weighted
        )

        original_summary = summary.copy(deep=True)

        add_improvement_statistics(summary)

        pd.testing.assert_frame_equal(
            summary, original_summary
        )


if __name__ == "__main__":
    unittest.main()
