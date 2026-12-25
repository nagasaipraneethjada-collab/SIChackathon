
import copy
import json
import tempfile
import unittest

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from models.spatial_model import SpatialSaliencyModel
from models.temporal_spatial import TemporalSpatialModel

from evaluation.video.config import load_config
from evaluation.video.contracts import FrameSample
from evaluation.video.motion_contracts import MotionSample

from evaluation.video.spatial_adapter import (
    checkpoint_sha256,
)

from evaluation.video.temporal_adapter import (
    TemporalInferenceAdapter,
    load_temporal_model,
)


ATOL = 1e-5
RTOL = 1e-4


def make_model(width=64):

    with torch.random.fork_rng(devices=[]):

        torch.manual_seed(42)

        spatial = SpatialSaliencyModel(
            pretrained=False
        )

        model = TemporalSpatialModel(
            spatial,
            hid_ch=width,
        ).eval()

        with torch.no_grad():

            model.proj_out.weight.normal_(
                0.0, 0.02
            )

            model.proj_out.bias.zero_()

    return model


def make_inputs(
    video_id=41,
    index=1,
    rgb=None,
    cut=False,
    flow=None,
):

    first = index == 1
    reset = first or cut

    if rgb is None:

        generator = torch.Generator()

        generator.manual_seed(
            video_id * 1000 + index
        )

        rgb = torch.rand(
            3, 192, 256,
            generator=generator,
        )

    if flow is None:
        flow = torch.zeros(2, 6, 8)

    frame = FrameSample(
        video_id=video_id,
        frame_index=index,
        rgb=rgb.clone(),
        original_size=(192, 256),
        is_scene_cut=cut,
    )

    motion = MotionSample(
        video_id=video_id,
        frame_index=index,
        previous_frame_index=(
            None if first else index - 1
        ),
        feature_flow=flow.clone(),
        evaluation_flow=(
            None if reset
            else torch.zeros(2, 48, 64)
        ),
        is_scene_cut=cut,
        should_reset=reset,
        histogram_distance=(
            None if first
            else 0.9 if cut
            else 0.1
        ),
    )

    return frame, motion


class TemporalTestBase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.temporary = (
            tempfile.TemporaryDirectory()
        )

        cls.addClassCleanup(
            cls.temporary.cleanup
        )

        cls.root = Path(
            cls.temporary.name
        )

        cls.reference = make_model(64)

        cls.state = (
            cls.reference.state_dict()
        )

        cls.weights = (
            cls.root / "temporal.pt"
        )

        torch.save(
            {
                "model": cls.state,
                "epoch": 7,
                "val": 0.425,
            },
            cls.weights,
        )

    def make_adapter(
        self,
        device="cpu",
        name="temporal",
        weights=None,
    ):

        return TemporalInferenceAdapter(
            model_name=name,
            weights=(
                self.weights
                if weights is None
                else weights
            ),
            device=device,
        )

    def save_checkpoint(
        self,
        checkpoint,
        filename="candidate.pt",
    ):

        path = self.root / filename

        torch.save(checkpoint, path)

        return path

    def assert_close(
        self,
        actual,
        expected,
        atol=ATOL,
        rtol=RTOL,
    ):

        torch.testing.assert_close(
            actual,
            expected,
            atol=atol,
            rtol=rtol,
        )

    def assert_rejected_checkpoint(
        self,
        checkpoint,
    ):

        path = self.save_checkpoint(
            checkpoint
        )

        with self.assertRaises(
            (ValueError, RuntimeError, TypeError)
        ):

            load_temporal_model(
                path, "cpu"
            )

    def snapshot(self, adapter):

        return (
            adapter.previous_video_id,
            adapter.previous_frame_index,
            (
                None
                if adapter.hidden_state is None
                else adapter.hidden_state.clone()
            ),
        )

    def assert_state_preserved(
        self,
        adapter,
        snapshot,
    ):

        video, index, hidden = snapshot

        self.assertEqual(
            adapter.previous_video_id,
            video,
        )

        self.assertEqual(
            adapter.previous_frame_index,
            index,
        )

        if hidden is None:

            self.assertIsNone(
                adapter.hidden_state
            )

        else:

            self.assertTrue(
                torch.equal(
                    adapter.hidden_state,
                    hidden,
                )
            )


class TestTemporalCheckpoint(
    TemporalTestBase
):

    def test_nested_checkpoint(self):

        model, metadata = (
            load_temporal_model(
                self.weights, "cpu"
            )
        )

        self.assertEqual(
            metadata["checkpoint_format"],
            "nested_model",
        )

        self.assertEqual(
            metadata["epoch"], 7
        )

        self.assertEqual(
            metadata["val"], 0.425
        )

        for name, tensor in self.state.items():

            self.assertTrue(
                torch.equal(
                    tensor,
                    model.state_dict()[name],
                )
            )

    def test_plain_checkpoint(self):

        path = self.save_checkpoint(
            self.state
        )

        model, metadata = (
            load_temporal_model(
                path, "cpu"
            )
        )

        self.assertEqual(
            metadata["checkpoint_format"],
            "plain_state_dict",
        )

        for name, tensor in self.state.items():

            self.assertTrue(
                torch.equal(
                    tensor,
                    model.state_dict()[name],
                )
            )

    def test_variable_hidden_channels(self):

        for width in (16, 32, 64, 96):

            with self.subTest(width=width):

                model = make_model(width)

                path = self.save_checkpoint(
                    model.state_dict()
                )

                adapter = self.make_adapter(
                    weights=path
                )

                self.assertEqual(
                    adapter.hidden_channels,
                    width,
                )

                self.assertEqual(
                    adapter.metadata()[
                        "hidden_state_bytes"
                    ],
                    width * 6 * 8 * 4,
                )

                self.assertEqual(
                    adapter.parameter_count,
                    sum(
                        p.numel()
                        for p in model.parameters()
                    ),
                )

    def test_spatial_weights_preserved(self):

        state = dict(self.state)

        name = next(
            name
            for name, tensor in state.items()
            if name.startswith("spatial.")
            and tensor.is_floating_point()
        )

        state[name] = (
            state[name].clone() + 0.01
        )

        path = self.save_checkpoint(
            state
        )

        adapter = self.make_adapter(
            weights=path
        )

        self.assertTrue(
            torch.equal(
                adapter.model.state_dict()[name],
                state[name],
            )
        )

        self.assertFalse(
            torch.equal(
                adapter.model.state_dict()[name],
                self.state[name],
            )
        )

    def test_missing_checkpoint(self):

        with self.assertRaises(
            FileNotFoundError
        ):

            load_temporal_model(
                self.root / "missing.pt",
                "cpu",
            )

    def test_invalid_checkpoint_structure(self):

        for value in (
            [],
            {},
            {"model": None},
            {"model": {"weight": 42}},
        ):

            with self.subTest(
                value=str(value)
            ):

                self.assert_rejected_checkpoint(
                    value
                )

    def test_missing_parameters(self):

        for name in (
            "proj_in.0.weight",
            "gru.cell.gates.weight",
            "proj_out.bias",
        ):

            with self.subTest(name=name):

                state = dict(self.state)

                del state[name]

                self.assert_rejected_checkpoint(
                    state
                )

    def test_unexpected_parameters(self):

        state = dict(self.state)

        state["unexpected.weight"] = (
            torch.zeros(1)
        )

        self.assert_rejected_checkpoint(
            state
        )

    def test_incomplete_spatial_checkpoint(self):

        state = {
            name: tensor
            for name, tensor
            in self.state.items()
            if not name.startswith("spatial.")
        }

        self.assert_rejected_checkpoint(
            state
        )

    def test_invalid_tensor_shapes(self):

        cases = (
            (
                "proj_in.0.weight",
                (64, 575, 1, 1),
            ),
            (
                "proj_in.0.weight",
                (0, 576, 1, 1),
            ),
            (
                "proj_out.weight",
                (576, 32, 1, 1),
            ),
        )

        for name, shape in cases:

            with self.subTest(
                name=name, shape=shape
            ):

                state = dict(self.state)

                state[name] = (
                    torch.zeros(shape)
                )

                self.assert_rejected_checkpoint(
                    state
                )

    def test_invalid_tensor_precision(self):

        for dtype in (
            torch.float64,
            torch.float16,
            torch.int64,
            torch.complex64,
        ):

            with self.subTest(dtype=dtype):

                state = dict(self.state)

                state["proj_out.weight"] = (
                    state["proj_out.weight"]
                    .to(dtype)
                )

                self.assert_rejected_checkpoint(
                    state
                )

    def test_nonfinite_parameters(self):

        for value in (
            float("nan"),
            float("inf"),
            float("-inf"),
        ):

            with self.subTest(value=value):

                state = dict(self.state)

                state["proj_out.bias"] = (
                    state["proj_out.bias"].clone()
                )

                state["proj_out.bias"][0] = value

                self.assert_rejected_checkpoint(
                    state
                )

    def test_invalid_normalization(self):

        for name in ("mean", "std"):

            with self.subTest(name=name):

                state = dict(self.state)

                state[name] = (
                    torch.zeros_like(state[name])
                )

                self.assert_rejected_checkpoint(
                    state
                )

    def test_invalid_checkpoint_metadata(self):

        cases = {
            "epoch": (-1, 1.5, True, "7"),
            "val": (
                float("nan"),
                float("inf"),
                True,
                "0.425",
            ),
        }

        for name, values in cases.items():

            for value in values:

                with self.subTest(
                    name=name,
                    value=value,
                ):

                    self.assert_rejected_checkpoint(
                        {
                            "model": self.state,
                            name: value,
                        }
                    )

    def test_frozen_inference_model(self):

        adapter = self.make_adapter()

        self.assertFalse(
            adapter.model.training
        )

        self.assertTrue(
            all(
                not p.requires_grad
                for p in adapter.model.parameters()
            )
        )

        self.assertEqual(
            adapter.parameter_count,
            1310193,
        )

    def test_checkpoint_provenance(self):

        adapter = self.make_adapter()

        self.assertEqual(
            adapter.weights_sha256,
            checkpoint_sha256(self.weights),
        )

        self.assertEqual(
            adapter.metadata()[
                "weights_size_bytes"
            ],
            self.weights.stat().st_size,
        )


class TestTemporalConfiguration(
    TemporalTestBase
):

    def make_config(self):

        config = copy.deepcopy(
            load_config(check_weights=False)
        )

        config["inference"]["device"] = "cpu"

        for settings in config["models"].values():

            settings["enabled"] = False

        config["models"]["spatial_temporal"][
            "enabled"
        ] = True

        config["models"]["spatial_temporal"][
            "weights"
        ] = str(self.weights)

        return config

    def test_from_config(self):

        adapter = (
            TemporalInferenceAdapter.from_config(
                self.make_config(),
                "spatial_temporal",
            )
        )

        self.assertEqual(
            adapter.model_name,
            "spatial_temporal",
        )

        self.assertEqual(
            adapter.device.type,
            "cpu",
        )

        self.assertEqual(
            adapter.weights.resolve(),
            self.weights.resolve(),
        )

    def test_unknown_model(self):

        with self.assertRaises(ValueError):

            TemporalInferenceAdapter.from_config(
                self.make_config(),
                "unknown_model",
            )

    def test_disabled_model(self):

        with self.assertRaises(ValueError):

            TemporalInferenceAdapter.from_config(
                self.make_config(),
                "spatial_temporal_finetuned",
            )

    def test_spatial_model_rejected(self):

        config = self.make_config()

        config["models"]["spatial_salicon"][
            "enabled"
        ] = True

        config["models"]["spatial_salicon"][
            "weights"
        ] = str(self.weights)

        with self.assertRaises(ValueError):

            TemporalInferenceAdapter.from_config(
                config,
                "spatial_salicon",
            )


class TestTemporalStreaming(
    TemporalTestBase
):

    def setUp(self):

        self.adapter = self.make_adapter()

    def test_initial_state(self):

        self.assertIsNone(
            self.adapter.hidden_state
        )

        self.assertIsNone(
            self.adapter.previous_video_id
        )

        self.assertIsNone(
            self.adapter.previous_frame_index
        )

    def test_first_frame_prediction(self):

        prediction = self.adapter.predict(
            *make_inputs()
        )

        self.assertEqual(
            prediction.prediction.shape,
            (1, 192, 256),
        )

        self.assertEqual(
            prediction.prediction.dtype,
            torch.float32,
        )

        self.assertEqual(
            prediction.prediction.device.type,
            "cpu",
        )

        self.assertTrue(
            torch.isfinite(
                prediction.prediction
            ).all().item()
        )

        self.assertGreaterEqual(
            prediction.prediction.min().item(),
            0,
        )

        self.assertLessEqual(
            prediction.prediction.max().item(),
            1,
        )

        self.assertEqual(
            self.adapter.hidden_state.shape,
            (1, 64, 6, 8),
        )

    def test_frame_identity(self):

        prediction = self.adapter.predict(
            *make_inputs(41, 1)
        )

        self.assertEqual(
            prediction.model_name,
            "temporal",
        )

        self.assertEqual(
            prediction.video_id,
            41,
        )

        self.assertEqual(
            prediction.frame_index,
            1,
        )

    def test_continuous_memory(self):

        self.adapter.predict(
            *make_inputs(41, 1)
        )

        hidden = (
            self.adapter.hidden_state.clone()
        )

        self.adapter.predict(
            *make_inputs(41, 2)
        )

        self.assertFalse(
            torch.equal(
                hidden,
                self.adapter.hidden_state,
            )
        )

        self.assertEqual(
            self.adapter.previous_frame_index,
            2,
        )

    def test_explicit_reset(self):

        self.adapter.predict(
            *make_inputs()
        )

        self.adapter.reset()

        self.assertIsNone(
            self.adapter.hidden_state
        )

        self.assertIsNone(
            self.adapter.previous_video_id
        )

        self.assertIsNone(
            self.adapter.previous_frame_index
        )

    def test_scene_cut_isolation(self):

        fresh = self.make_adapter(
            name="fresh"
        )

        for index in (1, 2, 3):

            self.adapter.predict(
                *make_inputs(41, index)
            )

        for index in (1, 2, 3):

            rgb = make_inputs(
                42, index
            )[0].rgb

            stitched = self.adapter.predict(
                *make_inputs(
                    41,
                    index + 3,
                    rgb=rgb,
                    cut=(index == 1),
                )
            )

            isolated = fresh.predict(
                *make_inputs(
                    42,
                    index,
                    rgb=rgb,
                )
            )

            self.assert_close(
                stitched.prediction,
                isolated.prediction,
            )

            self.assert_close(
                self.adapter.hidden_state,
                fresh.hidden_state,
            )

    def test_video_boundary_isolation(self):

        fresh = self.make_adapter(
            name="fresh"
        )

        for index in (1, 2, 3):

            self.adapter.predict(
                *make_inputs(41, index)
            )

        for index in (1, 2, 3):

            pair = make_inputs(42, index)

            actual = self.adapter.predict(
                *pair
            )

            expected = fresh.predict(
                *pair
            )

            self.assert_close(
                actual.prediction,
                expected.prediction,
            )

            self.assert_close(
                self.adapter.hidden_state,
                fresh.hidden_state,
            )

    def test_independent_adapters(self):

        other = self.make_adapter(
            name="other"
        )

        self.adapter.predict(
            *make_inputs(41, 1)
        )

        other.predict(
            *make_inputs(42, 1)
        )

        snapshot = self.snapshot(other)

        self.adapter.predict(
            *make_inputs(41, 2)
        )

        self.adapter.reset()

        self.assert_state_preserved(
            other, snapshot
        )

    def test_input_preservation(self):

        frame, motion = make_inputs()

        rgb = frame.rgb.clone()

        flow = motion.feature_flow.clone()

        self.adapter.predict(
            frame, motion
        )

        self.assertTrue(
            torch.equal(frame.rgb, rgb)
        )

        self.assertTrue(
            torch.equal(
                motion.feature_flow,
                flow,
            )
        )

    def test_reproducibility(self):

        pairs = [
            make_inputs(41, index)
            for index in (1, 2, 3)
        ]

        first = [
            self.adapter.predict(
                *pair
            ).prediction
            for pair in pairs
        ]

        hidden = (
            self.adapter.hidden_state.clone()
        )

        self.adapter.reset()

        second = [
            self.adapter.predict(
                *pair
            ).prediction
            for pair in pairs
        ]

        for a, b in zip(first, second):

            self.assertTrue(
                torch.equal(a, b)
            )

        self.assertTrue(
            torch.equal(
                hidden,
                self.adapter.hidden_state,
            )
        )

    def test_metadata_serialization(self):

        metadata = self.adapter.metadata()

        json.dumps(
            metadata,
            allow_nan=False,
        )

        self.assertTrue(
            metadata["stateful"]
        )

        self.assertTrue(
            metadata["continuous_video"]
        )

        self.assertTrue(
            metadata["shared_motion_input"]
        )

        self.assertEqual(
            metadata["hidden_state_bytes"],
            12288,
        )

        self.assertEqual(
            metadata["flow_direction"],
            "current_to_previous",
        )

    def test_inference_latency(self):

        prediction = self.adapter.predict(
            *make_inputs()
        )

        self.assertGreaterEqual(
            prediction.inference_ms,
            0,
        )


class TestTemporalReliability(
    TemporalTestBase
):

    def setUp(self):

        self.adapter = self.make_adapter()

        for index in (1, 2):

            self.adapter.predict(
                *make_inputs(41, index)
            )

    def assert_invalid_input(
        self,
        frame,
        motion,
    ):

        snapshot = self.snapshot(
            self.adapter
        )

        with self.assertRaises(
            (ValueError, TypeError, RuntimeError)
        ):

            self.adapter.predict(
                frame, motion
            )

        self.assert_state_preserved(
            self.adapter,
            snapshot,
        )

    def test_invalid_frame_sequences(self):

        for video, index in (
            (41, 2),
            (41, 4),
            (41, 1),
            (42, 2),
        ):

            with self.subTest(
                video=video,
                index=index,
            ):

                self.assert_invalid_input(
                    *make_inputs(video, index)
                )

    def test_invalid_initial_frame(self):

        self.adapter.reset()

        self.assert_invalid_input(
            *make_inputs(41, 2)
        )

    def test_mismatched_motion_identity(self):

        frame, motion = make_inputs(
            41, 3
        )

        for changes in (
            {"video_id": 42},
            {"frame_index": 4},
        ):

            with self.subTest(
                changes=changes
            ):

                self.assert_invalid_input(
                    frame,
                    replace(
                        motion,
                        **changes,
                    ),
                )

    def test_invalid_motion_reset(self):

        frame, motion = make_inputs(
            41, 3
        )

        self.assert_invalid_input(
            frame,
            replace(
                motion,
                should_reset=True,
            ),
        )

    def test_invalid_flow_direction(self):

        frame, motion = make_inputs(
            41, 3
        )

        self.assert_invalid_input(
            frame,
            replace(
                motion,
                flow_direction=(
                    "previous_to_current"
                ),
            ),
        )

    def test_invalid_flow_tensor(self):

        frame, motion = make_inputs(
            41, 3
        )

        for flow in (
            torch.zeros(2, 8, 6),
            torch.full(
                (2, 6, 8),
                float("nan"),
            ),
        ):

            with self.subTest(
                shape=tuple(flow.shape)
            ):

                self.assert_invalid_input(
                    frame,
                    replace(
                        motion,
                        feature_flow=flow,
                    ),
                )

    def test_invalid_rgb(self):

        frame, motion = make_inputs(
            41, 3
        )

        for value in (
            float("nan"),
            2.0,
            -1.0,
        ):

            with self.subTest(value=value):

                self.assert_invalid_input(
                    replace(
                        frame,
                        rgb=torch.full(
                            (3, 192, 256),
                            value,
                        ),
                    ),
                    motion,
                )

    def verify_failure_recovery(self, pair):

        reference = self.make_adapter(
            name="reference"
        )

        for index in (1, 2):

            reference.predict(
                *make_inputs(41, index)
            )

        snapshot = self.snapshot(
            self.adapter
        )

        with patch.object(
            self.adapter.model.spatial,
            "decode",
            side_effect=RuntimeError(
                "Synthetic decoder failure"
            ),
        ):

            with self.assertRaisesRegex(
                RuntimeError,
                "Synthetic decoder failure",
            ):

                self.adapter.predict(*pair)

        self.assert_state_preserved(
            self.adapter,
            snapshot,
        )

        actual = self.adapter.predict(*pair)

        expected = reference.predict(*pair)

        self.assertTrue(
            torch.equal(
                actual.prediction,
                expected.prediction,
            )
        )

        self.assertTrue(
            torch.equal(
                self.adapter.hidden_state,
                reference.hidden_state,
            )
        )

    def test_normal_failure_recovery(self):

        self.verify_failure_recovery(
            make_inputs(41, 3)
        )

    def test_scene_cut_failure_recovery(self):

        self.verify_failure_recovery(
            make_inputs(41, 3, cut=True)
        )

    def test_new_video_failure_recovery(self):

        self.verify_failure_recovery(
            make_inputs(42, 1)
        )


class TestTemporalEquivalence(
    TemporalTestBase
):

    def make_sequence(self, length=6):

        generator = torch.Generator()

        generator.manual_seed(123)

        frames = torch.rand(
            1, length, 3, 192, 256,
            generator=generator,
        )

        flows = (
            torch.rand(
                1, length, 2, 6, 8,
                generator=generator,
            ) - 0.5
        ) * 0.8

        resets = torch.zeros(
            1, length,
            dtype=torch.bool,
        )

        resets[:, 0] = True

        if length > 3:

            resets[:, 3] = True

        flows[:, resets[0]] = 0

        return frames, flows, resets

    def stream(
        self,
        adapter,
        frames,
        flows,
        resets,
        remove_memory=False,
    ):

        adapter.reset()

        outputs = []
        hidden = []

        for t in range(frames.shape[1]):

            pair = make_inputs(
                41,
                t + 1,
                rgb=frames[0, t],
                cut=(
                    t > 0
                    and resets[0, t].item()
                ),
                flow=flows[0, t],
            )

            if remove_memory:

                adapter.hidden_state = None

            result = adapter.predict(*pair)

            outputs.append(
                result.prediction
            )

            hidden.append(
                adapter.hidden_state.cpu().clone()
            )

        return (
            torch.stack(outputs).unsqueeze(0),
            torch.stack(hidden, dim=1),
        )

    @torch.inference_mode()
    def reference_sequence(
        self,
        adapter,
        frames,
        flows,
        resets,
    ):

        device = adapter.device

        frames = frames.to(device)
        flows = flows.to(device)
        resets = resets.to(device)

        model = adapter.model

        predictions = model(
            frames,
            flows,
            resets,
        )

        b, t = frames.shape[:2]

        normalized = (
            frames.flatten(0, 1)
            - model.mean
        ) / model.std

        features = model.spatial.encode(
            normalized
        )

        projected = model.proj_in(
            features
        ).reshape(
            b, t, -1, 6, 8
        )

        hidden = model.gru(
            projected,
            flows,
            resets,
        )

        return (
            predictions.cpu(),
            hidden.cpu(),
        )

    def test_cpu_sequence_equivalence(self):

        adapter = self.make_adapter()

        for length in (1, 6, 12):

            with self.subTest(length=length):

                inputs = self.make_sequence(
                    length
                )

                actual, actual_hidden = (
                    self.stream(
                        adapter,
                        *inputs,
                    )
                )

                expected, expected_hidden = (
                    self.reference_sequence(
                        adapter,
                        *inputs,
                    )
                )

                self.assert_close(
                    actual,
                    expected,
                )

                self.assert_close(
                    actual_hidden,
                    expected_hidden,
                )

    def test_memory_negative_control(self):

        adapter = self.make_adapter()

        frames, flows, resets = (
            self.make_sequence(6)
        )

        actual, actual_hidden = (
            self.stream(
                adapter,
                frames,
                flows,
                resets,
            )
        )

        _, memoryless_hidden = (
            self.stream(
                adapter,
                frames,
                flows,
                resets,
                remove_memory=True,
            )
        )

        self.assert_close(
            actual_hidden[:, 0],
            memoryless_hidden[:, 0],
        )

        self.assertGreater(
            (
                actual_hidden[:, 1:]
                - memoryless_hidden[:, 1:]
            ).abs().max().item(),
            ATOL,
        )

        self.assertTrue(
            torch.isfinite(actual).all().item()
        )

    def test_variable_width_equivalence(self):

        for width in (16, 32, 96):

            with self.subTest(width=width):

                model = make_model(width)

                path = self.save_checkpoint(
                    model.state_dict()
                )

                adapter = self.make_adapter(
                    weights=path
                )

                inputs = self.make_sequence(4)

                actual, actual_hidden = (
                    self.stream(
                        adapter,
                        *inputs,
                    )
                )

                expected, expected_hidden = (
                    self.reference_sequence(
                        adapter,
                        *inputs,
                    )
                )

                self.assert_close(
                    actual,
                    expected,
                )

                self.assert_close(
                    actual_hidden,
                    expected_hidden,
                )

    @unittest.skipUnless(
        torch.backends.mps.is_available(),
        "MPS unavailable",
    )
    def test_mps_sequence_equivalence(self):

        adapter = self.make_adapter(
            device="mps"
        )

        inputs = self.make_sequence(6)

        actual, actual_hidden = (
            self.stream(
                adapter,
                *inputs,
            )
        )

        expected, expected_hidden = (
            self.reference_sequence(
                adapter,
                *inputs,
            )
        )

        self.assert_close(
            actual,
            expected,
        )

        self.assert_close(
            actual_hidden,
            expected_hidden,
        )

        self.assertEqual(
            adapter.hidden_state.device.type,
            "mps",
        )

    @unittest.skipUnless(
        torch.backends.mps.is_available(),
        "MPS unavailable",
    )
    def test_cpu_mps_agreement(self):

        cpu = self.make_adapter(
            device="cpu"
        )

        mps = self.make_adapter(
            device="mps"
        )

        inputs = self.make_sequence(6)

        cpu_output, cpu_hidden = (
            self.stream(cpu, *inputs)
        )

        mps_output, mps_hidden = (
            self.stream(mps, *inputs)
        )

        self.assert_close(
            cpu_output,
            mps_output,
            atol=1e-4,
            rtol=1e-3,
        )

        self.assert_close(
            cpu_hidden,
            mps_hidden,
            atol=1e-4,
            rtol=1e-3,
        )


if __name__ == "__main__":

    unittest.main()
