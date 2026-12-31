"""Optional integration tests using trained temporal weights."""

import unittest

from pathlib import Path
from copy import deepcopy

import numpy as np
import torch

import test_runner

from evaluation.video.spatial_adapter import (
    load_spatial_model,
)

from evaluation.video.temporal_adapter import (
    load_temporal_model,
)

from evaluation.video.runner import run_evaluation

from evaluation.video.output import sha256_file


ROOT = Path(__file__).resolve().parents[2]

WEIGHTS = ROOT / "checkpoints/temporal_v1"

SPATIAL = ROOT / (
    "docs/spatial_v1/weights/spatial_model_v1.pth"
)

CHECKPOINTS = {
    0: (
        "temporal_spatial_v1.pth",
        "ad13fb937992e6d48632f8d713c1ba51f7c12a987b140c3358467460209c22fa",
        1,
    ),
    1: (
        "temporal_spatial_v1_seed1.pth",
        "557b656cc49b2f5f3c1d4e419e32ada5f6dd343ded6634f92d179a19b873747e",
        2,
    ),
    2: (
        "temporal_spatial_v1_seed2.pth",
        "57af5dad6155fd43b023b1545010079f7c0c265084ae09360d2df0dba2347519",
        1,
    ),
}


CHECKPOINTS["v2_seed0"] = (
    "temporal_spatial_v2_seed0.pth",
    "93fe50c227514b403e0d7077b4ac6fc42f2b4b3ff9d551d629da78e28dd5ae2a",
    2,
)


CHECKPOINTS["v2_seed1"] = (
    "temporal_spatial_v2_seed1.pth",
    "38603081740b8c490eac7408f0a093c1a99151065e40fb6b4eb53f794ab05590",
    2,
)


CHECKPOINTS["v2_seed2"] = (
    "temporal_spatial_v2_seed2.pth",
    "55c88b273d90d080f62f6a48cae04866f0e7529d427d2dec8526c0b3daa61cda",
    2,
)


class TestTrainedCheckpoints(unittest.TestCase):

    def checkpoint(self, seed):

        filename, digest, epoch = CHECKPOINTS[seed]

        path = (
            ROOT / "checkpoints/temporal_v2" / filename
            if isinstance(seed, str) and seed.startswith("v2_seed")
            else WEIGHTS / filename
        )

        if not path.is_file():

            self.skipTest(
                f"Trained seed {seed} unavailable locally"
            )

        self.assertEqual(
            sha256_file(path), digest
        )

        return path, epoch

    def verify_checkpoint(self, seed):

        path, epoch = self.checkpoint(seed)

        spatial = load_spatial_model(
            SPATIAL,
            device="cpu",
        )

        model, metadata = load_temporal_model(
            path,
            device="cpu",
        )

        self.assertEqual(
            metadata["checkpoint_format"],
            "nested_model",
        )

        self.assertEqual(
            metadata["hidden_channels"], 64
        )

        self.assertEqual(
            metadata["epoch"], epoch
        )

        self.assertEqual(
            sum(
                p.numel()
                for p in model.parameters()
            ),
            1310193,
        )

        self.assertFalse(model.training)

        self.assertFalse(model.spatial.training)

        self.assertTrue(
            all(
                not p.requires_grad
                for p in model.parameters()
            )
        )

        reference = spatial.state_dict()

        candidate = model.spatial.state_dict()

        self.assertEqual(
            set(reference), set(candidate)
        )

        self.assertEqual(
            len(reference), 284
        )

        for name in reference:

            with self.subTest(tensor=name):

                self.assertTrue(
                    torch.equal(
                        reference[name],
                        candidate[name],
                    )
                )

        self.assertGreater(
            torch.count_nonzero(
                model.proj_out.weight
            ).item(),
            0,
        )

    def verify_inference(self, seed):

        path, _ = self.checkpoint(seed)

        fixture = test_runner.TestEvaluationRunner()

        fixture.setUp()

        config = deepcopy(fixture.config)

        config["inference"]["device"] = "cpu"

        config["models"]["spatial_temporal"][
            "weights"
        ] = str(path)

        run = run_evaluation(
            config,
            frame_source_factory=fixture.frame_source,
        )

        run.validate()

        self.assertEqual(
            run.evaluation.progress.total_frames, 8
        )

        self.assertEqual(
            len(run.evaluation.frame_records), 16
        )

        self.assertEqual(
            len(run.evaluation.transition_records), 12
        )

        self.assertEqual(
            run.evaluation.progress.total_scene_cuts, 1
        )

        reference = {
            row["frame_id"]: row["mse"]
            for row in run.evaluation.frame_records
            if row["model_name"] == "spatial_salicon"
            and row["spatial_status"] == "valid"
        }

        candidate = {
            row["frame_id"]: row["mse"]
            for row in run.evaluation.frame_records
            if row["model_name"] == "spatial_temporal"
            and row["spatial_status"] == "valid"
        }

        self.assertEqual(
            set(reference), set(candidate)
        )

        self.assertEqual(
            len(reference), 6
        )

        self.assertTrue(
            any(
                abs(reference[key] - candidate[key])
                > 1e-7
                for key in reference
            )
        )

        cuts = [
            row
            for row in run.evaluation.transition_records
            if row["is_scene_cut"]
        ]

        self.assertEqual(len(cuts), 2)

        self.assertTrue(
            all(
                row["temporal_status"] == "skipped"
                for row in cuts
            )
        )

        valid = [
            row
            for row in run.evaluation.transition_records
            if row["temporal_status"] == "valid"
        ]

        self.assertGreater(len(valid), 0)

        for row in valid:

            self.assertTrue(
                np.isfinite(row["raw_mc_error"])
            )

            self.assertTrue(
                np.isfinite(
                    row["normalized_mc_error"]
                )
            )

        self.assertFalse(
            run.aggregation.frame_comparison.empty
        )

        self.assertFalse(
            run.aggregation.temporal_comparison.empty
        )

        metadata = run.evaluation.model_metadata[
            "spatial_temporal"
        ]

        self.assertEqual(
            metadata["weights_sha256"],
            CHECKPOINTS[seed][1],
        )

    def test_v2_seed0_checkpoint(self):

        self.verify_checkpoint("v2_seed0")

    def test_v2_seed0_inference(self):

        self.verify_inference("v2_seed0")

    def test_v2_seed1_checkpoint(self):
        self.verify_checkpoint("v2_seed1")

    def test_v2_seed1_inference(self):
        self.verify_inference("v2_seed1")

    def test_v2_seed2_checkpoint(self):
        self.verify_checkpoint("v2_seed2")

    def test_v2_seed2_inference(self):
        self.verify_inference("v2_seed2")

    def test_seed0_checkpoint(self):

        self.verify_checkpoint(0)

    def test_seed1_checkpoint(self):

        self.verify_checkpoint(1)

    def test_seed2_checkpoint(self):

        self.verify_checkpoint(2)

    def test_seed0_inference(self):

        self.verify_inference(0)

    def test_seed1_inference(self):

        self.verify_inference(1)

    def test_seed2_inference(self):

        self.verify_inference(2)


if __name__ == "__main__":

    unittest.main()
