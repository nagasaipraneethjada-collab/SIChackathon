"""Regression tests for the common spatial inference adapter."""

import hashlib
import json
import math
import tempfile
import unittest

from pathlib import Path
from copy import deepcopy
from unittest.mock import patch

import torch

from models.spatial_model import SpatialSaliencyModel

from evaluation.video.config import (
    load_config,
    resolve_project_path,
)

from evaluation.video.contracts import FrameSample

from evaluation.video.spatial_adapter import (
    SpatialInferenceAdapter,
    checkpoint_sha256,
    load_spatial_model,
    synchronize_device,
)


class TestSpatialInferenceAdapter(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(
            prefix="spatial_adapter_test_"
        )

        cls.addClassCleanup(cls.temp.cleanup)

        cls.root = Path(cls.temp.name)
        cls.weights = cls.root / "spatial_test.pth"

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)

            cls.reference = SpatialSaliencyModel(
                pretrained=False
            ).eval()

        torch.save(
            cls.reference.state_dict(),
            cls.weights,
        )

        cls.adapter = SpatialInferenceAdapter(
            model_name="spatial_test",
            weights=str(cls.weights),
            device="cpu",
        )

        generator = torch.Generator().manual_seed(42)

        cls.rgb = torch.rand(
            (3, 192, 256),
            generator=generator,
            dtype=torch.float32,
        )

        cls.frame = FrameSample(
            video_id=41,
            frame_index=1,
            rgb=cls.rgb,
            original_size=(480, 640),
        ).validate()

        cls.prediction = cls.adapter.predict(cls.frame)

    def test_parameter_count(self):
        self.assertEqual(
            self.adapter.parameter_count,
            1014449,
        )

    def test_evaluation_mode(self):
        self.assertFalse(self.adapter.model.training)

        self.assertTrue(
            all(
                not module.training
                for module in self.adapter.model.modules()
            )
        )

    def test_frozen_parameters(self):
        self.assertTrue(
            all(
                not p.requires_grad
                for p in self.adapter.model.parameters()
            )
        )

    def test_normalization(self):
        mean = torch.tensor(
            [0.485, 0.456, 0.406]
        ).view(1, 3, 1, 1)

        std = torch.tensor(
            [0.229, 0.224, 0.225]
        ).view(1, 3, 1, 1)

        expected = (
            self.rgb.unsqueeze(0) - mean
        ) / std

        self.assertTrue(
            torch.equal(
                self.adapter.prepare_input(self.frame),
                expected,
            )
        )

    def test_prediction_identity(self):
        self.assertEqual(
            self.prediction.model_name,
            "spatial_test",
        )

        self.assertEqual(self.prediction.video_id, 41)
        self.assertEqual(self.prediction.frame_index, 1)

    def test_prediction_shape(self):
        self.assertEqual(
            tuple(self.prediction.prediction.shape),
            (1, 192, 256),
        )

    def test_prediction_dtype_and_device(self):
        self.assertEqual(
            self.prediction.prediction.dtype,
            torch.float32,
        )

        self.assertEqual(
            self.prediction.prediction.device.type,
            "cpu",
        )

    def test_prediction_range(self):
        prediction = self.prediction.prediction

        self.assertTrue(
            torch.isfinite(prediction).all().item()
        )

        self.assertGreaterEqual(
            prediction.min().item(), 0
        )

        self.assertLessEqual(
            prediction.max().item(), 1
        )

    def test_inference_latency(self):
        latency = self.prediction.inference_ms

        self.assertTrue(math.isfinite(latency))
        self.assertGreaterEqual(latency, 0)

    def test_no_gradient_tracking(self):
        self.assertFalse(
            self.prediction.prediction.requires_grad
        )

        self.assertIsNone(
            self.prediction.prediction.grad_fn
        )

    def test_input_preservation(self):
        original = self.frame.rgb.clone()

        self.adapter.predict(self.frame)

        self.assertTrue(
            torch.equal(self.frame.rgb, original)
        )

    def test_independent_reference_agreement(self):
        mean = torch.tensor(
            [0.485, 0.456, 0.406]
        ).view(1, 3, 1, 1)

        std = torch.tensor(
            [0.229, 0.224, 0.225]
        ).view(1, 3, 1, 1)

        normalized = (
            self.rgb.unsqueeze(0) - mean
        ) / std

        with torch.inference_mode():
            expected = self.reference(normalized)[0]

        self.assertTrue(
            torch.equal(
                self.prediction.prediction,
                expected,
            )
        )

    def test_repeated_inference(self):
        repeated = self.adapter.predict(self.frame)

        self.assertTrue(
            torch.equal(
                self.prediction.prediction,
                repeated.prediction,
            )
        )

    def test_frame_independence(self):
        other = FrameSample(
            video_id=42,
            frame_index=1,
            rgb=torch.zeros_like(self.rgb),
            original_size=(480, 640),
        )

        self.adapter.predict(other)

        repeated = self.adapter.predict(self.frame)

        self.assertTrue(
            torch.equal(
                self.prediction.prediction,
                repeated.prediction,
            )
        )

    def test_reset_no_operation(self):
        self.adapter.reset()

        repeated = self.adapter.predict(self.frame)

        self.assertTrue(
            torch.equal(
                self.prediction.prediction,
                repeated.prediction,
            )
        )

    def test_prediction_contract(self):
        self.assertIs(
            self.prediction.validate_against(self.frame),
            self.prediction,
        )

    def test_metadata_serializable(self):
        metadata = self.adapter.metadata()

        json.dumps(metadata)

        self.assertEqual(
            metadata["model_type"], "spatial"
        )

        self.assertFalse(metadata["stateful"])

        self.assertEqual(
            metadata["output_postprocessing"],
            "none",
        )

        self.assertEqual(
            metadata["latency_scope"],
            "synchronized_model_forward",
        )

    def test_checkpoint_checksum(self):
        expected = hashlib.sha256(
            self.weights.read_bytes()
        ).hexdigest()

        self.assertEqual(
            checkpoint_sha256(self.weights),
            expected,
        )

        self.assertEqual(
            self.adapter.weights_sha256,
            expected,
        )

    def test_missing_checkpoint_rejected(self):
        with self.assertRaises(FileNotFoundError):
            load_spatial_model(
                self.root / "missing.pth",
                "cpu",
            )

    def test_nested_checkpoint_rejected(self):
        path = self.root / "nested.pth"

        torch.save(
            {"model_state_dict": self.reference.state_dict()},
            path,
        )

        with self.assertRaises(ValueError):
            load_spatial_model(path, "cpu")

    def test_incomplete_checkpoint_rejected(self):
        path = self.root / "incomplete.pth"

        state = dict(self.reference.state_dict())

        state.pop("encoder.features.0.0.weight")

        torch.save(state, path)

        with self.assertRaises(RuntimeError):
            load_spatial_model(path, "cpu")

    def test_invalid_model_name_rejected(self):
        with self.assertRaises(ValueError):
            SpatialInferenceAdapter(
                "",
                str(self.weights),
                "cpu",
            )

    def test_unsupported_device_rejected(self):
        with self.assertRaises(ValueError):
            SpatialInferenceAdapter(
                "spatial_test",
                str(self.weights),
                "meta",
            )

    def test_invalid_frame_type_rejected(self):
        with self.assertRaises(TypeError):
            self.adapter.predict(self.rgb)

    def test_invalid_rgb_range_rejected(self):
        frame = FrameSample(
            video_id=41,
            frame_index=1,
            rgb=torch.full(
                (3, 192, 256),
                2.0,
                dtype=torch.float32,
            ),
            original_size=(480, 640),
        )

        with self.assertRaises(ValueError):
            self.adapter.predict(frame)

    def test_invalid_output_shape_rejected(self):
        with patch.object(
            self.adapter.model,
            "forward",
            return_value=torch.zeros(
                (1, 1, 48, 64)
            ),
        ):
            with self.assertRaises(ValueError):
                self.adapter.predict(self.frame)

    def test_nonfinite_output_rejected(self):
        with patch.object(
            self.adapter.model,
            "forward",
            return_value=torch.full(
                (1, 1, 192, 256),
                float("nan"),
            ),
        ):
            with self.assertRaises(ValueError):
                self.adapter.predict(self.frame)

    def test_from_config(self):
        config = load_config(check_weights=False)

        config["inference"]["device"] = "cpu"

        config["models"]["spatial_salicon"][
            "weights"
        ] = str(self.weights)

        adapter = SpatialInferenceAdapter.from_config(
            config,
            "spatial_salicon",
        )

        self.assertEqual(
            adapter.model_name,
            "spatial_salicon",
        )

        self.assertEqual(
            adapter.device.type,
            "cpu",
        )

    def test_cpu_synchronization(self):
        self.assertIsNone(
            synchronize_device("cpu")
        )

    @unittest.skipUnless(
        torch.backends.mps.is_available(),
        "MPS unavailable",
    )
    def test_mps_agreement(self):
        adapter = SpatialInferenceAdapter(
            "spatial_test",
            str(self.weights),
            "mps",
        )

        prediction = adapter.predict(self.frame)

        self.assertTrue(
            torch.allclose(
                prediction.prediction,
                self.prediction.prediction,
                atol=1e-5,
                rtol=1e-4,
            )
        )

        self.assertEqual(
            prediction.prediction.device.type,
            "cpu",
        )

    @unittest.skipUnless(
        torch.cuda.is_available(),
        "CUDA unavailable",
    )
    def test_cuda_agreement(self):
        adapter = SpatialInferenceAdapter(
            "spatial_test",
            str(self.weights),
            "cuda",
        )

        prediction = adapter.predict(self.frame)

        self.assertTrue(
            torch.allclose(
                prediction.prediction,
                self.prediction.prediction,
                atol=1e-5,
                rtol=1e-4,
            )
        )

        self.assertEqual(
            prediction.prediction.device.type,
            "cpu",
        )

    def test_exported_checkpoint_integration(self):
        config = load_config(check_weights=False)

        weights = resolve_project_path(
            config["models"]["spatial_salicon"]["weights"]
        )

        if not weights.is_file():
            self.skipTest(
                "Exported spatial checkpoint unavailable"
            )

        adapter = SpatialInferenceAdapter(
            "spatial_salicon",
            str(weights),
            "cpu",
        )

        self.assertEqual(
            adapter.weights_sha256,
            "4269c9361cbfb1f8d4325e6dcc9ec6ccf121ecb2da9be92c338bd1e5ef8d88c1",
        )

        prediction = adapter.predict(self.frame)

        self.assertIs(
            prediction.validate_against(self.frame),
            prediction,
        )

        reference = SpatialSaliencyModel(
            pretrained=False
        ).eval()

        reference.load_state_dict(
            torch.load(
                weights,
                map_location="cpu",
                weights_only=True,
            ),
            strict=True,
        )

        with torch.inference_mode():
            expected = reference(
                adapter.prepare_input(self.frame)
            )[0]

        self.assertTrue(
            torch.equal(
                prediction.prediction,
                expected,
            )
        )


if __name__ == "__main__":
    unittest.main()