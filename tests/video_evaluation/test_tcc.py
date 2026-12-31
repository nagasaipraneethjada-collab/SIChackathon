"""Unit tests for motion-compensated temporal correlation."""

import unittest

import torch

from evaluation.video.tcc import (
    masked_pearson,
    motion_compensated_tcc,
    evaluate_tcc_pair,
)

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample,
    TransitionSample,
)

from motion.optical_flow import in_bounds_mask


class TCCTests(unittest.TestCase):

    def setUp(self):
        self.base = torch.zeros(1, 192, 256)
        self.base[:, 48:144, 64:128] = 0.8

        self.flow = torch.zeros(1, 2, 48, 64)

        self.mask = torch.ones(
            1, 1, 48, 64, dtype=torch.bool
        )

    def test_identical_maps(self):
        value, reason = motion_compensated_tcc(
            self.base, self.base,
            self.flow, self.mask,
        )
        self.assertIsNone(reason)
        self.assertAlmostEqual(value, 1.0, places=6)

    def test_negative_correlation(self):
        value, reason = motion_compensated_tcc(
            self.base, 1 - self.base,
            self.flow, self.mask,
        )
        self.assertIsNone(reason)
        self.assertAlmostEqual(value, -1.0, places=6)

    def test_brightness_invariance(self):
        value, reason = motion_compensated_tcc(
            self.base, self.base / 8 + 0.1,
            self.flow, self.mask,
        )
        self.assertIsNone(reason)
        self.assertAlmostEqual(value, 1.0, places=6)

    def test_zero_correlation(self):
        x = torch.tensor([1., -1., 1., -1.])
        y = torch.tensor([1., 1., -1., -1.])
        mask = torch.ones_like(x, dtype=torch.bool)

        value, reason = masked_pearson(x, y, mask)

        self.assertIsNone(reason)
        self.assertAlmostEqual(value, 0.0, places=7)

    def test_mask_excludes_invalid_pixels(self):
        x = torch.tensor([0., 1., 2., 100.])
        y = torch.tensor([0., 1., 2., -100.])
        mask = torch.tensor([True, True, True, False])

        value, reason = masked_pearson(x, y, mask)

        self.assertIsNone(reason)
        self.assertAlmostEqual(value, 1.0, places=7)

    def test_constant_previous_map(self):
        value, reason = motion_compensated_tcc(
            torch.ones_like(self.base),
            self.base,
            self.flow, self.mask,
        )
        self.assertIsNone(value)
        self.assertEqual(reason, "constant_map")

    def test_constant_current_map(self):
        value, reason = motion_compensated_tcc(
            self.base,
            torch.zeros_like(self.base),
            self.flow, self.mask,
        )
        self.assertIsNone(value)
        self.assertEqual(reason, "constant_map")

    def test_no_valid_pixels(self):
        value, reason = motion_compensated_tcc(
            self.base, self.base,
            self.flow, torch.zeros_like(self.mask),
        )
        self.assertIsNone(value)
        self.assertEqual(
            reason, "insufficient_correlation_pixels"
        )

    def test_single_valid_pixel(self):
        mask = torch.zeros_like(self.mask)
        mask[..., 0, 0] = True

        value, reason = motion_compensated_tcc(
            self.base, self.base,
            self.flow, mask,
        )
        self.assertIsNone(value)
        self.assertEqual(
            reason, "insufficient_correlation_pixels"
        )

    def test_missing_ground_truth(self):
        value, reason = motion_compensated_tcc(
            None, self.base,
            self.flow, self.mask,
        )
        self.assertIsNone(value)
        self.assertEqual(reason, "missing_ground_truth")

    def test_motion_compensation(self):
        shifted = torch.zeros_like(self.base)
        shifted[..., 4:] = self.base[..., :-4]

        flow = self.flow.clone()
        flow[:, 0] = -1.0

        mask = in_bounds_mask(flow).bool()

        compensated, reason = motion_compensated_tcc(
            self.base, shifted, flow, mask,
        )

        uncompensated, _ = motion_compensated_tcc(
            self.base, shifted, self.flow, mask,
        )

        self.assertIsNone(reason)
        self.assertAlmostEqual(
            compensated, 1.0, places=5
        )
        self.assertGreater(compensated, uncompensated)

    def test_prediction_and_gt_independence(self):
        rgb = torch.full((3, 192, 256), 0.4)

        f0 = FrameSample(
            video_id=601,
            frame_index=1,
            rgb=rgb,
            original_size=(480, 640),
            saliency=self.base,
        )

        f1 = FrameSample(
            video_id=601,
            frame_index=2,
            rgb=rgb,
            original_size=(480, 640),
            saliency=1 - self.base,
        )

        p0 = PredictionSample(
            model_name="test",
            video_id=601,
            frame_index=1,
            prediction=self.base,
        )

        p1 = PredictionSample(
            model_name="test",
            video_id=601,
            frame_index=2,
            prediction=self.base,
        )

        transition = TransitionSample(
            previous=p0,
            current=p1,
            flow=self.flow.squeeze(0),
        )

        result = evaluate_tcc_pair(
            transition, f0, f1,
            self.flow, self.mask,
        )

        self.assertAlmostEqual(
            result["tcc"], 1.0, places=6
        )
        self.assertAlmostEqual(
            result["gt_tcc"], -1.0, places=6
        )
        self.assertEqual(result["tcc_status"], "valid")
        self.assertEqual(result["gt_tcc_status"], "valid")



class TCCIntegrationTests(unittest.TestCase):

    def setUp(self):
        self.base = torch.zeros(1, 192, 256)
        self.base[:, 48:144, 64:128] = 0.8
        self.rgb = torch.full((3, 192, 256), 0.4)
        self.flow = torch.zeros(2, 48, 64)

    def record(
        self,
        model="reference",
        index=2,
        current=None,
        cut=False,
        missing_flow=False,
        missing_gt=False,
        current_rgb=None,
        enabled=True,
    ):
        from evaluation.video.transition_records import (
            build_transition_record,
        )

        if current is None:
            current = self.base

        f0 = FrameSample(
            video_id=601,
            frame_index=index - 1,
            rgb=self.rgb,
            original_size=(480, 640),
            saliency=self.base,
        )

        f1 = FrameSample(
            video_id=601,
            frame_index=index,
            rgb=(
                self.rgb if current_rgb is None
                else current_rgb
            ),
            original_size=(480, 640),
            saliency=(
                None if missing_gt else self.base
            ),
            is_scene_cut=cut,
        )

        p0 = PredictionSample(
            model_name=model,
            video_id=601,
            frame_index=index - 1,
            prediction=self.base,
        )

        p1 = PredictionSample(
            model_name=model,
            video_id=601,
            frame_index=index,
            prediction=current,
        )

        transition = TransitionSample(
            previous=p0,
            current=p1,
            flow=(
                None if missing_flow else self.flow
            ),
            is_scene_cut=cut,
        )

        return build_transition_record(
            transition,
            f0,
            f1,
            compute_tcc=enabled,
        )

    def test_enabled_transition(self):
        from evaluation.video.temporal_aggregation import (
            validate_transition_records,
        )

        record = self.record()
        validate_transition_records([record])

        self.assertEqual(len(record), 24)
        self.assertEqual(record["tcc_status"], "valid")
        self.assertEqual(record["gt_tcc_status"], "valid")
        self.assertAlmostEqual(record["tcc"], 1, places=6)
        self.assertAlmostEqual(record["gt_tcc"], 1, places=6)

    def test_scene_cut_excludes_both(self):
        record = self.record(cut=True)

        for metric in ("tcc", "gt_tcc"):
            self.assertIsNone(record[metric])
            self.assertEqual(
                record[f"{metric}_status"], "skipped"
            )
            self.assertEqual(
                record[f"{metric}_exclusion_reason"],
                "scene_cut",
            )

    def test_missing_flow_excludes_both(self):
        record = self.record(missing_flow=True)

        for metric in ("tcc", "gt_tcc"):
            self.assertIsNone(record[metric])
            self.assertEqual(
                record[f"{metric}_exclusion_reason"],
                "missing_flow",
            )

    def test_photometric_exclusion(self):
        record = self.record(
            current_rgb=torch.ones_like(self.rgb)
        )

        for metric in ("tcc", "gt_tcc"):
            self.assertIsNone(record[metric])
            self.assertEqual(
                record[f"{metric}_exclusion_reason"],
                "no_photometrically_valid_pixels",
            )

    def test_constant_prediction_preserves_errors(self):
        record = self.record(
            current=torch.zeros_like(self.base)
        )

        self.assertEqual(
            record["temporal_status"], "valid"
        )
        self.assertIsNotNone(record["raw_mc_error"])
        self.assertIsNone(record["tcc"])
        self.assertEqual(
            record["tcc_exclusion_reason"], "constant_map"
        )
        self.assertEqual(record["gt_tcc_status"], "valid")

    def test_missing_gt_preserves_prediction_tcc(self):
        record = self.record(missing_gt=True)

        self.assertEqual(record["tcc_status"], "valid")
        self.assertIsNone(record["gt_tcc"])
        self.assertEqual(
            record["gt_tcc_exclusion_reason"],
            "missing_ground_truth",
        )

    def test_disabled_tcc_preserves_existing_errors(self):
        enabled = self.record()
        disabled = self.record(enabled=False)

        for metric in (
            "raw_mc_error", "normalized_mc_error"
        ):
            self.assertEqual(
                enabled[metric], disabled[metric]
            )

        for metric in ("tcc", "gt_tcc"):
            self.assertIsNone(disabled[metric])
            self.assertEqual(
                disabled[f"{metric}_status"], "disabled"
            )

    def test_metric_specific_aggregation(self):
        from evaluation.video.temporal_aggregation import (
            aggregate_temporal_summary,
        )

        records = [
            self.record(),
            self.record(index=3, current=1-self.base),
            self.record(
                index=4,
                current=torch.zeros_like(self.base),
            ),
            self.record(index=5, cut=True),
        ]

        summary = aggregate_temporal_summary(
            records,
            metric_names=(
                "raw_mc_error", "tcc", "gt_tcc"
            ),
        )

        rows = summary.loc[
            summary["aggregation"].eq(
                "transition_weighted"
            )
        ].set_index("metric")

        self.assertEqual(
            rows.loc["raw_mc_error", "valid_count"], 3
        )
        self.assertEqual(
            rows.loc["tcc", "valid_count"], 2
        )
        self.assertEqual(
            rows.loc["gt_tcc", "valid_count"], 3
        )
        self.assertAlmostEqual(
            rows.loc["tcc", "mean"], 0, places=6
        )
        self.assertAlmostEqual(
            rows.loc["gt_tcc", "mean"], 1, places=6
        )

    def test_paired_tcc_comparison(self):
        import math

        from evaluation.video.temporal_comparison import (
            compare_temporal_models,
        )

        records = [
            self.record(current=1-self.base),
            self.record(model="candidate"),
        ]

        summary = compare_temporal_models(
            records,
            "reference",
            "candidate",
            metric_names=("tcc", "gt_tcc"),
        )

        row = summary.loc[
            summary["metric"].eq("tcc")
            & summary["aggregation"].eq(
                "transition_weighted"
            )
        ].iloc[0]

        self.assertAlmostEqual(
            row["absolute_improvement"], 2, places=6
        )
        self.assertTrue(
            math.isnan(row["relative_improvement_pct"])
        )
        self.assertEqual(
            row["performance_status"], "improved"
        )

        gt = summary.loc[
            summary["metric"].eq("gt_tcc")
        ]

        self.assertTrue(
            gt["performance_status"]
            .eq("reference_only").all()
        )

    def test_invalid_correlation_rejected(self):
        from evaluation.video.temporal_aggregation import (
            validate_transition_records,
        )

        record = self.record()
        record["tcc"] = 1.1

        with self.assertRaises(ValueError):
            validate_transition_records([record])

    def test_csv_roundtrip(self):
        import io
        import pandas as pd

        from evaluation.video.temporal_aggregation import (
            aggregate_temporal_summary,
        )

        records = [
            self.record(),
            self.record(index=3, cut=True),
            self.record(index=4, missing_gt=True),
        ]

        original = pd.DataFrame(records)
        restored = pd.read_csv(
            io.StringIO(original.to_csv(index=False))
        )

        names = ("tcc", "gt_tcc")

        pd.testing.assert_frame_equal(
            aggregate_temporal_summary(original, names),
            aggregate_temporal_summary(restored, names),
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
