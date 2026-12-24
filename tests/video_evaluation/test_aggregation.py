"""Regression tests for common video metric aggregation."""

import unittest
from copy import deepcopy

import numpy as np
import pandas as pd
import torch

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample,
    MODEL_SIZE,
)

from evaluation.video.records import (
    build_unified_frame_record,
)

from evaluation.video.aggregation import (
    validate_metric_names,
    validate_frame_records,
    get_metric_values,
    summarize_values,
    aggregate_per_video,
    aggregate_frame_weighted,
    aggregate_video_weighted,
    aggregate_coverage,
    aggregate_exclusion_reasons,
    PER_VIDEO_COLUMNS,
    MODEL_SUMMARY_COLUMNS,
    COVERAGE_COLUMNS,
    EXCLUSION_COLUMNS,
)


METRICS = ("cc", "kl")


def make_record(
    video_id,
    frame_index,
    value,
    model_name="spatial",
):
    rgb = torch.zeros(
        (3, *MODEL_SIZE),
        dtype=torch.float32,
    )

    target = torch.zeros(
        (1, *MODEL_SIZE),
        dtype=torch.float32,
    )

    target[:, 40:100, 50:120] = 1.0

    frame = FrameSample(
        video_id=video_id,
        frame_index=frame_index,
        rgb=rgb,
        original_size=MODEL_SIZE,
        saliency=(
            target if value is not None
            else None
        ),
    )

    prediction = PredictionSample(
        model_name=model_name,
        video_id=video_id,
        frame_index=frame_index,
        prediction=torch.full_like(
            target, 0.5
        ),
    )

    record = build_unified_frame_record(
        frame,
        prediction,
        spatial_metric_names=METRICS,
    )

    if value is not None:
        record["cc"] = float(value)
        record["kl"] = float(1.0 - value)

    return record


class TestAggregation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.base_records = [
            make_record(1, 1, 0.2),
            make_record(1, 2, 0.4),
            make_record(1, 3, 0.6),
            make_record(2, 1, 0.8),
            make_record(2, 2, None),
            make_record(3, 1, None),
        ]

    def setUp(self):
        self.records = deepcopy(
            self.base_records
        )

    def test_valid_metric_names(self):
        self.assertEqual(
            validate_metric_names(METRICS),
            METRICS,
        )

    def test_invalid_metric_names(self):
        for names in (
            (),
            ("unknown",),
            ("cc", "cc"),
            (1,),
        ):
            with self.subTest(names=names):
                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    validate_metric_names(names)

    def test_record_schema(self):
        result = validate_frame_records(
            self.records, METRICS
        )
        self.assertEqual(
            result.shape, (6, 31)
        )

    def test_dataframe_input(self):
        a = validate_frame_records(
            self.records, METRICS
        )
        b = validate_frame_records(
            pd.DataFrame(self.records),
            METRICS,
        )
        pd.testing.assert_frame_equal(a, b)

    def test_duplicate_frame_rejected(self):
        self.records.append(
            deepcopy(self.records[0])
        )
        with self.assertRaises(ValueError):
            validate_frame_records(
                self.records, METRICS
            )

    def test_invalid_frame_identity(self):
        self.records[0]["frame_id"] = "invalid"
        with self.assertRaises(ValueError):
            validate_frame_records(
                self.records, METRICS
            )

    def test_missing_column_rejected(self):
        del self.records[0]["cc"]
        with self.assertRaises(
            (TypeError, ValueError)
        ):
            validate_frame_records(
                self.records, METRICS
            )

    def test_infinite_metric_rejected(self):
        self.records[0]["cc"] = np.inf
        with self.assertRaises(ValueError):
            validate_frame_records(
                self.records, METRICS
            )

    def test_out_of_bounds_metric_rejected(self):
        self.records[0]["cc"] = 1.5
        with self.assertRaises(ValueError):
            validate_frame_records(
                self.records, METRICS
            )

    def test_valid_status_missing_value(self):
        self.records[0]["cc"] = None
        with self.assertRaises(ValueError):
            validate_frame_records(
                self.records, METRICS
            )

    def test_skipped_status_numeric_value(self):
        self.records[-1]["cc"] = 0.0
        with self.assertRaises(ValueError):
            validate_frame_records(
                self.records, METRICS
            )

    def test_valid_values_only(self):
        values = get_metric_values(
            self.records, "cc", METRICS
        )
        np.testing.assert_allclose(
            values, [0.2, 0.4, 0.6, 0.8]
        )

    def test_zero_and_negative_values(self):
        self.records[0]["cc"] = 0.0
        self.records[1]["cc"] = -0.5

        values = get_metric_values(
            self.records, "cc", METRICS
        )

        np.testing.assert_allclose(
            values, [0.0, -0.5, 0.6, 0.8]
        )

    def test_population_statistics(self):
        result = summarize_values(
            [0.2, 0.4, 0.6, 0.8]
        )
        self.assertAlmostEqual(
            result["mean"], 0.5
        )
        self.assertAlmostEqual(
            result["std"], np.sqrt(0.05)
        )
        self.assertEqual(result["min"], 0.2)
        self.assertEqual(result["max"], 0.8)

    def test_empty_statistics(self):
        result = summarize_values([])
        self.assertTrue(
            all(
                np.isnan(value)
                for value in result.values()
            )
        )

    def test_per_video_schema(self):
        result = aggregate_per_video(
            self.records, METRICS
        )
        self.assertEqual(result.shape, (6, 13))
        self.assertEqual(
            tuple(result.columns),
            PER_VIDEO_COLUMNS,
        )

    def test_per_video_statistics(self):
        result = aggregate_per_video(
            self.records, METRICS
        )
        row = result.loc[
            result["video_id"].eq(1)
            & result["metric"].eq("cc")
        ].iloc[0]

        self.assertEqual(row["valid_count"], 3)
        self.assertAlmostEqual(
            row["mean"], 0.4
        )
        self.assertAlmostEqual(
            row["std"], np.std([0.2, 0.4, 0.6])
        )

    def test_all_invalid_video_retained(self):
        result = aggregate_per_video(
            self.records, METRICS
        )
        rows = result.loc[
            result["video_id"].eq(3)
        ]

        self.assertEqual(len(rows), 2)
        self.assertTrue(
            rows["valid_count"].eq(0).all()
        )
        self.assertTrue(
            rows["mean"].isna().all()
        )

    def test_frame_weighted_statistics(self):
        result = aggregate_frame_weighted(
            self.records, METRICS
        )
        row = result.set_index("metric").loc["cc"]

        self.assertEqual(
            tuple(result.columns),
            MODEL_SUMMARY_COLUMNS,
        )
        self.assertAlmostEqual(
            row["mean"], 0.5
        )
        self.assertAlmostEqual(
            row["std"], np.sqrt(0.05)
        )
        self.assertEqual(row["valid_count"], 4)

    def test_video_weighted_statistics(self):
        result = aggregate_video_weighted(
            self.records, METRICS
        )
        row = result.set_index("metric").loc["cc"]

        self.assertAlmostEqual(
            row["mean"], 0.6
        )
        self.assertAlmostEqual(
            row["std"], 0.2
        )
        self.assertAlmostEqual(
            row["min"], 0.4
        )
        self.assertAlmostEqual(
            row["max"], 0.8
        )
        self.assertEqual(row["valid_videos"], 2)

    def test_weighting_coverage_consistency(self):
        a = aggregate_frame_weighted(
            self.records, METRICS
        )
        b = aggregate_video_weighted(
            self.records, METRICS
        )

        columns = [
            "total_frames",
            "total_videos",
            "valid_count",
            "valid_videos",
            "skipped_count",
            "missing_count",
            "valid_fraction",
        ]

        pd.testing.assert_frame_equal(
            a[columns], b[columns]
        )

    def test_coverage_statistics(self):
        result = aggregate_coverage(
            self.records, METRICS
        )
        self.assertEqual(
            tuple(result.columns),
            COVERAGE_COLUMNS,
        )

        row = result.set_index("metric").loc["cc"]

        expected = {
            "total_frames": 6,
            "requested_frames": 6,
            "valid_frames": 4,
            "skipped_frames": 2,
            "not_requested_frames": 0,
            "total_videos": 3,
            "requested_videos": 3,
            "valid_videos": 2,
            "fully_valid_videos": 1,
            "partially_valid_videos": 1,
            "unavailable_videos": 1,
        }

        for key, value in expected.items():
            self.assertEqual(row[key], value)

        self.assertAlmostEqual(
            row["frame_coverage"], 4 / 6
        )
        self.assertAlmostEqual(
            row["video_coverage"], 2 / 3
        )

    def test_exclusion_statistics(self):
        result = aggregate_exclusion_reasons(
            self.records, METRICS
        )

        self.assertEqual(
            tuple(result.columns),
            EXCLUSION_COLUMNS,
        )

        self.assertEqual(len(result), 2)
        self.assertTrue(
            result["excluded_count"].eq(2).all()
        )
        self.assertTrue(
            result["affected_videos"].eq(2).all()
        )
        self.assertTrue(
            result["exclusion_reason"].eq(
                "missing_saliency"
            ).all()
        )

        np.testing.assert_allclose(
            result["fraction_of_requested"],
            2 / 6,
        )

        np.testing.assert_allclose(
            result["fraction_of_skipped"],
            1.0,
        )

    def test_empty_exclusion_report(self):
        result = aggregate_exclusion_reasons(
            self.records[:4], METRICS
        )
        self.assertEqual(result.shape, (0, 9))
        self.assertEqual(
            tuple(result.columns),
            EXCLUSION_COLUMNS,
        )

    def test_unrequested_metrics(self):
        result = aggregate_frame_weighted(
            self.records,
            METRICS,
            include_unrequested=True,
        )

        self.assertEqual(len(result), 7)

        row = result.set_index("metric").loc["nss"]

        self.assertEqual(
            row["not_requested_count"], 6
        )
        self.assertEqual(row["valid_count"], 0)
        self.assertEqual(row["skipped_count"], 0)
        self.assertTrue(np.isnan(row["mean"]))
        self.assertTrue(
            np.isnan(row["valid_fraction"])
        )

    def test_all_invalid_model(self):
        result = aggregate_frame_weighted(
            self.records[-1:], METRICS
        )
        self.assertEqual(len(result), 2)
        self.assertTrue(
            result["valid_count"].eq(0).all()
        )
        self.assertTrue(
            result["mean"].isna().all()
        )

    def test_model_isolation(self):
        extra = make_record(
            1, 1, -0.5,
            model_name="other",
        )

        result = aggregate_frame_weighted(
            self.records + [extra],
            METRICS,
        )

        row = result.loc[
            result["model_name"].eq("spatial")
            & result["metric"].eq("cc")
        ].iloc[0]

        self.assertAlmostEqual(
            row["mean"], 0.5
        )

    def test_input_order_independence(self):
        for function in (
            aggregate_per_video,
            aggregate_frame_weighted,
            aggregate_video_weighted,
            aggregate_coverage,
            aggregate_exclusion_reasons,
        ):
            with self.subTest(
                function=function.__name__
            ):
                a = function(
                    self.records, METRICS
                )
                b = function(
                    list(reversed(self.records)),
                    METRICS,
                )

                pd.testing.assert_frame_equal(
                    a, b,
                    check_exact=False,
                    rtol=1e-12,
                    atol=1e-15,
                )

    def test_input_preservation(self):
        original = deepcopy(self.records)

        for function in (
            aggregate_per_video,
            aggregate_frame_weighted,
            aggregate_video_weighted,
            aggregate_coverage,
            aggregate_exclusion_reasons,
        ):
            function(self.records, METRICS)

        self.assertEqual(
            self.records, original
        )


if __name__ == "__main__":
    unittest.main()
