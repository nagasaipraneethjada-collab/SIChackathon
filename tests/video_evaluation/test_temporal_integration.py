"""Regression tests for the common temporal evaluation pipeline."""

import hashlib
import io
import math
import unittest
from pathlib import Path

import pandas as pd
import torch

from motion.optical_flow import warp, in_bounds_mask

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample,
    TransitionSample,
)

from evaluation.video.transition_records import (
    TRANSITION_RECORD_COLUMNS,
    build_transition_record,
)

from evaluation.video.temporal_aggregation import (
    validate_transition_records,
    aggregate_temporal_per_video,
    aggregate_temporal_summary,
    aggregate_temporal_exclusions,
)

from evaluation.video.temporal_comparison import (
    match_common_valid_transitions,
    compare_temporal_models,
    compare_temporal_coverage,
)

from evaluation.video.scene_cut_recovery import (
    compute_recovery_errors,
    evaluate_recovery_errors,
    evaluate_scene_cut_recovery,
)

from evaluation.video.recovery_aggregation import (
    build_recovery_record,
    validate_recovery_records,
    aggregate_recovery_summary,
)


class TemporalIntegrationTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rgb = torch.full((3, 192, 256), 0.4)
        cls.flow = torch.zeros(2, 48, 64)

        cls.base = torch.zeros(1, 192, 256)
        cls.base[:, 48:144, 64:128] = 0.8

        cls.changed = cls.base.clone()
        cls.changed[:, 80:112, 128:192] = 0.6

    def record(
        self,
        model="reference",
        video=41,
        index=2,
        previous=None,
        current=None,
        flow="zero",
        cut=False,
        current_rgb=None,
        **kwargs,
    ):
        previous = (
            self.base if previous is None else previous
        )

        current = (
            self.changed if current is None else current
        )

        if isinstance(flow, str):
            flow = self.flow

        current_rgb = (
            self.rgb if current_rgb is None else current_rgb
        )

        f0 = FrameSample(
            video_id=video,
            frame_index=index - 1,
            rgb=self.rgb,
            original_size=(480, 640),
        )

        f1 = FrameSample(
            video_id=video,
            frame_index=index,
            rgb=current_rgb,
            original_size=(480, 640),
            is_scene_cut=cut,
        )

        p0 = PredictionSample(
            model_name=model,
            video_id=video,
            frame_index=index - 1,
            prediction=previous,
        )

        p1 = PredictionSample(
            model_name=model,
            video_id=video,
            frame_index=index,
            prediction=current,
        )

        transition = TransitionSample(
            previous=p0,
            current=p1,
            flow=flow,
            is_scene_cut=cut,
        )

        return build_transition_record(
            transition, f0, f1, **kwargs
        )

    def pair(self):
        return [
            self.record(model="reference"),
            self.record(
                model="candidate",
                current=self.base,
            ),
        ]

    def test_01_imported_motion_source(self):
        root = Path(__file__).resolve().parents[2]
        path = root / "motion" / "optical_flow.py"

        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        self.assertEqual(
            digest,
            "bd1a8980bbd8009de03ac4d0a86f780ae"
            "6fbeb5293fe6c4bcf641d4850a961fd",
        )

    def test_02_zero_flow_identity(self):
        x = torch.rand(
            1, 1, 48, 64,
            generator=torch.Generator().manual_seed(42),
        )

        actual = warp(x, self.flow.unsqueeze(0))

        torch.testing.assert_close(
            actual, x, atol=1e-5, rtol=1e-5
        )

    def test_03_zero_flow_mask(self):
        mask = in_bounds_mask(
            self.flow.unsqueeze(0)
        )

        self.assertEqual(int(mask.sum()), 3072)

    def test_04_invalid_flow_mask(self):
        flow = self.flow.clone()
        flow[0] = 100

        mask = in_bounds_mask(flow.unsqueeze(0))

        self.assertEqual(int(mask.sum()), 0)

    def test_05_transition_schema(self):
        record = self.record()

        self.assertEqual(
            tuple(record), TRANSITION_RECORD_COLUMNS
        )

        self.assertEqual(len(record), 24)

    def test_06_analytical_raw_error(self):
        record = self.record()

        self.assertAlmostEqual(
            record["raw_mc_error"], 0.025, places=6
        )

    def test_07_identical_prediction_error(self):
        record = self.record(current=self.base)

        self.assertEqual(record["temporal_status"], "valid")

        self.assertAlmostEqual(
            record["raw_mc_error"], 0, places=6
        )

        self.assertAlmostEqual(
            record["normalized_mc_error"], 0, places=6
        )

    def test_08_brightness_normalization(self):
        original = self.record()

        dimmed = self.record(
            previous=self.base / 8,
            current=self.changed / 8,
        )

        self.assertAlmostEqual(
            original["raw_mc_error"] / 8,
            dimmed["raw_mc_error"],
            places=7,
        )

        self.assertTrue(math.isclose(
            original["normalized_mc_error"],
            dimmed["normalized_mc_error"],
            rel_tol=1e-3,
        ))

    def test_09_scene_cut_exclusion(self):
        record = self.record(cut=True)

        self.assertEqual(
            record["temporal_exclusion_reason"],
            "scene_cut",
        )

        self.assertIsNone(record["raw_mc_error"])
        self.assertIsNone(record["valid_pixels"])

    def test_10_missing_flow_exclusion(self):
        record = self.record(flow=None)

        self.assertEqual(
            record["temporal_exclusion_reason"],
            "missing_flow",
        )

        self.assertIsNone(record["normalized_mc_error"])

    def test_11_out_of_bounds_exclusion(self):
        flow = self.flow.clone()
        flow[0] = 100

        record = self.record(flow=flow)

        self.assertEqual(
            record["temporal_exclusion_reason"],
            "no_in_bounds_pixels",
        )

        self.assertEqual(record["valid_pixels"], 0)
        self.assertIsNone(record["raw_mc_error"])

    def test_12_photometric_exclusion(self):
        record = self.record(
            current_rgb=torch.ones_like(self.rgb)
        )

        self.assertEqual(
            record["temporal_exclusion_reason"],
            "no_photometrically_valid_pixels",
        )

        self.assertEqual(record["valid_pixels"], 0)

    def test_13_partial_mask(self):
        rgb = self.rgb.clone()
        rgb[:, :, :128] = 0.9

        record = self.record(current_rgb=rgb)

        self.assertEqual(record["valid_pixels"], 1536)

        self.assertAlmostEqual(
            record["valid_pixel_fraction"], 0.5
        )

    def test_14_minimum_valid_pixels(self):
        rgb = self.rgb.clone()
        rgb[:, :, :128] = 0.9

        record = self.record(
            current_rgb=rgb,
            min_valid_pixels=2000,
        )

        self.assertEqual(
            record["temporal_exclusion_reason"],
            "insufficient_valid_pixels",
        )

    def test_15_input_preservation(self):
        base = self.base.clone()
        changed = self.changed.clone()

        self.record()

        self.assertTrue(torch.equal(base, self.base))
        self.assertTrue(torch.equal(changed, self.changed))

    def test_16_deterministic_evaluation(self):
        self.assertEqual(
            self.record(), self.record()
        )

    def test_17_duplicate_transition_rejection(self):
        record = self.record()

        with self.assertRaises(ValueError):
            validate_transition_records([record, record])

    def test_18_invalid_metric_rejection(self):
        record = self.record()
        record["raw_mc_error"] = -1

        with self.assertRaises(ValueError):
            validate_transition_records([record])

    def test_19_temporal_aggregation(self):
        records = [
            self.record(current=self.base),
            self.record(index=3),
            self.record(index=4, cut=True),
        ]

        summary = aggregate_temporal_summary(records)

        row = summary.loc[
            summary["metric"].eq("raw_mc_error")
            & summary["aggregation"].eq(
                "transition_weighted"
            )
        ].iloc[0]

        self.assertEqual(row["valid_count"], 2)
        self.assertEqual(row["skipped_count"], 1)

        self.assertAlmostEqual(
            row["mean"], 0.0125, places=6
        )

    def test_20_unavailable_aggregation(self):
        summary = aggregate_temporal_summary([
            self.record(cut=True)
        ])

        self.assertTrue(summary["mean"].isna().all())
        self.assertTrue(summary["valid_count"].eq(0).all())

    def test_21_exclusion_aggregation(self):
        records = [
            self.record(cut=True),
            self.record(index=3, flow=None),
        ]

        summary = aggregate_temporal_exclusions(records)

        self.assertEqual(
            summary["excluded_count"].sum(), 2
        )

    def test_22_paired_comparison(self):
        summary = compare_temporal_models(
            self.pair(), "reference", "candidate"
        )

        self.assertEqual(len(summary), 4)

        for value in summary["relative_improvement_pct"]:
            self.assertAlmostEqual(value, 100, places=3)

    def test_23_common_transition_matching(self):
        matched = match_common_valid_transitions(
            self.pair(), "reference", "candidate"
        )

        self.assertEqual(len(matched), 2)

        self.assertTrue(
            matched["difference"].lt(0).all()
        )

    def test_24_metadata_mismatch(self):
        records = self.pair()

        records[1]["valid_pixels"] = 1536
        records[1]["valid_pixel_fraction"] = 0.5

        with self.assertRaises(ValueError):
            compare_temporal_models(
                records, "reference", "candidate"
            )

    def test_25_partial_coverage(self):
        records = self.pair()

        records.append(
            self.record(model="reference", index=3)
        )

        row = compare_temporal_coverage(
            records, "reference", "candidate"
        ).iloc[0]

        self.assertEqual(row["comparison_status"], "partial")
        self.assertEqual(row["common_valid_transitions"], 1)

    def test_26_zero_reference(self):
        records = [
            self.record(
                model="reference",
                previous=torch.zeros_like(self.base),
                current=torch.zeros_like(self.base),
            ),
            self.record(model="candidate"),
        ]

        summary = compare_temporal_models(
            records, "reference", "candidate"
        )

        self.assertTrue(
            summary["relative_improvement_pct"].isna().all()
        )

        self.assertTrue(
            summary["relative_improvement_status"]
            .eq("zero_reference").all()
        )

    def test_27_transition_csv_roundtrip(self):
        records = self.pair()

        records.append(
            self.record(
                model="reference", index=3, cut=True
            )
        )

        df = pd.DataFrame(records)

        restored = pd.read_csv(
            io.StringIO(df.to_csv(index=False))
        )

        pd.testing.assert_frame_equal(
            aggregate_temporal_summary(df),
            aggregate_temporal_summary(restored),
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )

    def test_28_recovery_at_target(self):
        result = evaluate_recovery_errors(
            torch.tensor([0.2, 0.1, 0.01, 0.01, 0.01])
        )

        self.assertEqual(result["recovery_frames"], 2)
        self.assertEqual(
            result["confirmation_frame_offset"], 4
        )

        self.assertIs(result["target_met"], True)

    def test_29_failed_recovery(self):
        result = evaluate_recovery_errors(
            torch.full((8,), 0.2)
        )

        self.assertEqual(
            result["recovery_status"], "not_recovered"
        )

        self.assertIsNone(result["recovery_frames"])
        self.assertIs(result["target_met"], False)

    def test_30_unknown_recovery(self):
        result = evaluate_recovery_errors(
            torch.tensor([0.01, 0.01])
        )

        self.assertEqual(
            result["recovery_status"],
            "insufficient_observation",
        )

        self.assertIsNone(result["target_met"])

    def test_31_strict_tolerance(self):
        result = evaluate_recovery_errors(
            torch.full((8,), 0.05, dtype=torch.float64)
        )

        self.assertEqual(
            result["recovery_status"], "not_recovered"
        )

    def test_32_incomplete_target_window(self):
        result = evaluate_recovery_errors(
            torch.full((3,), 0.2)
        )

        self.assertIsNone(result["target_met"])

    def test_33_recovery_tensor_alignment(self):
        shot_a = self.base.unsqueeze(0).repeat(3, 1, 1, 1)
        shot_b = self.changed.unsqueeze(0).repeat(5, 1, 1, 1)

        stitched = torch.cat([shot_a, shot_b])

        results = evaluate_scene_cut_recovery(
            stitched, shot_b, cut_idx=3
        )

        for result in results:
            self.assertEqual(result["recovery_frames"], 0)

    def test_34_recovery_brightness_normalization(self):
        shot_a = self.base.unsqueeze(0).repeat(3, 1, 1, 1)
        shot_b = self.changed.unsqueeze(0).repeat(5, 1, 1, 1)

        stitched = torch.cat([shot_a, shot_b / 8])

        errors = compute_recovery_errors(
            stitched, shot_b, cut_idx=3
        )

        self.assertLess(float(errors.max()), 1e-4)

    def recovery_records(self):
        sequences = [
            [0.01] * 8,
            [0.2] * 2 + [0.01] * 6,
            [0.2] * 8,
            [0.01] * 2,
        ]

        return [
            build_recovery_record(
                "model_a",
                f"cut_{index}",
                evaluate_recovery_errors(
                    torch.tensor(values)
                ),
            )
            for index, values in enumerate(sequences)
        ]

    def test_35_recovery_summary(self):
        row = aggregate_recovery_summary(
            self.recovery_records()
        ).iloc[0]

        self.assertEqual(row["total_cuts"], 4)
        self.assertEqual(row["recovered_cuts"], 2)
        self.assertEqual(row["target_successes"], 2)
        self.assertEqual(row["target_failures"], 1)
        self.assertEqual(row["target_unknown"], 1)

        self.assertAlmostEqual(
            row["mean_recovery_frames"], 1
        )

        self.assertAlmostEqual(
            row["target_success_rate"], 2 / 3
        )

        self.assertAlmostEqual(
            row["target_coverage"], 0.75
        )

    def test_36_duplicate_recovery_record(self):
        records = self.recovery_records()

        with self.assertRaises(ValueError):
            validate_recovery_records(
                records + [records[0]]
            )

    def test_37_recovery_csv_roundtrip(self):
        df = pd.DataFrame(self.recovery_records())

        restored = pd.read_csv(
            io.StringIO(df.to_csv(index=False))
        )

        pd.testing.assert_frame_equal(
            aggregate_recovery_summary(df),
            aggregate_recovery_summary(restored),
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
