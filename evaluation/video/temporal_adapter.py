
"""Stateful temporal inference for common video evaluation."""

import math
import time

from collections.abc import Mapping
from numbers import Real

import torch

from models.spatial_model import SpatialSaliencyModel
from models.temporal_spatial import TemporalSpatialModel

from evaluation.video.config import (
    validate_config,
    resolve_project_path,
    get_device,
)

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample,
    MODEL_HEIGHT,
    MODEL_WIDTH,
)

from evaluation.video.motion_contracts import (
    MotionSample,
    FEATURE_FLOW_SIZE,
)

from evaluation.video.spatial_adapter import (
    synchronize_device,
    checkpoint_sha256,
)


TEMPORAL_SOURCE_COMMIT = (
    "00a0731226231133fbdf745abf3d3ae68f36b6e1"
)


def extract_temporal_state_dict(checkpoint):
    """Accept a complete plain or nested model state dict."""

    if not isinstance(checkpoint, Mapping):
        raise ValueError(
            "Checkpoint must be a mapping."
        )

    metadata = {}

    if "model" in checkpoint:

        state = checkpoint["model"]

        checkpoint_format = "nested_model"

        if "epoch" in checkpoint:

            epoch = checkpoint["epoch"]

            if type(epoch) is not int or epoch < 0:
                raise ValueError(
                    "Invalid checkpoint epoch."
                )

            metadata["epoch"] = epoch

        if "val" in checkpoint:

            score = checkpoint["val"]

            if (
                isinstance(score, bool)
                or not isinstance(score, Real)
                or not math.isfinite(score)
            ):
                raise ValueError(
                    "Invalid checkpoint validation objective."
                )

            metadata["val"] = float(score)

    else:

        state = checkpoint

        checkpoint_format = "plain_state_dict"

    if (
        not isinstance(state, Mapping)
        or not state
    ):
        raise ValueError(
            "Missing complete temporal state dictionary."
        )

    for name, tensor in state.items():

        if (
            not isinstance(name, str)
            or not isinstance(tensor, torch.Tensor)
        ):
            raise ValueError(
                "State dictionary must contain named tensors."
            )

        if tensor.is_floating_point():

            if tensor.dtype != torch.float32:
                raise ValueError(
                    f"Expected float32 tensor: {name}"
                )

            if not torch.isfinite(tensor).all().item():
                raise ValueError(
                    f"Nonfinite checkpoint tensor: {name}"
                )

        elif tensor.is_complex():

            raise ValueError(
                f"Unsupported complex tensor: {name}"
            )

    metadata["checkpoint_format"] = checkpoint_format

    return state, metadata


def infer_hidden_channels(state):
    """Infer ConvGRU width from the input projection."""

    key = "proj_in.0.weight"

    if key not in state:
        raise ValueError(
            "Missing temporal input projection."
        )

    weight = state[key]

    if (
        not isinstance(weight, torch.Tensor)
        or weight.ndim != 4
        or tuple(weight.shape[1:]) != (576, 1, 1)
    ):
        raise ValueError(
            "Invalid temporal input projection shape."
        )

    hidden_channels = int(weight.shape[0])

    if hidden_channels <= 0:
        raise ValueError(
            "Invalid hidden channel count."
        )

    return hidden_channels


def load_temporal_model(weights, device="cpu"):
    """Load the complete temporal model without overwriting its spatial weights."""

    path = resolve_project_path(weights)

    if not path.is_file():
        raise FileNotFoundError(
            f"Temporal checkpoint not found: {path}"
        )

    device = torch.device(device)

    if device.type not in ("cpu", "mps", "cuda"):
        raise ValueError(
            f"Unsupported device: {device}"
        )

    if (
        device.type == "mps"
        and not torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS is unavailable.")

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("CUDA is unavailable.")

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    state, metadata = extract_temporal_state_dict(
        checkpoint
    )

    hidden_channels = infer_hidden_channels(state)

    spatial = SpatialSaliencyModel(
        pretrained=False
    )

    model = TemporalSpatialModel(
        spatial,
        hid_ch=hidden_channels,
    )

    expected_state = model.state_dict()

    # Prevent silent dtype conversion during strict loading.
    for name, expected in expected_state.items():

        if name in state:

            if state[name].dtype != expected.dtype:
                raise ValueError(
                    f"Checkpoint dtype mismatch: {name}"
                )

    model.load_state_dict(
        state,
        strict=True,
    )

    expected_mean = torch.tensor(
        [0.485, 0.456, 0.406],
        dtype=torch.float32,
    ).view(1, 3, 1, 1)

    expected_std = torch.tensor(
        [0.229, 0.224, 0.225],
        dtype=torch.float32,
    ).view(1, 3, 1, 1)

    if not torch.equal(model.mean, expected_mean):
        raise ValueError(
            "Checkpoint normalization mean mismatch."
        )

    if not torch.equal(model.std, expected_std):
        raise ValueError(
            "Checkpoint normalization std mismatch."
        )

    model.requires_grad_(False)

    model.to(
        device=device,
        dtype=torch.float32,
    )

    model.eval()

    metadata["hidden_channels"] = hidden_channels

    return model, metadata


class TemporalInferenceAdapter:
    """Continuous frame-by-frame temporal model inference."""

    def __init__(
        self,
        model_name,
        weights,
        device="cpu",
    ):

        if (
            not isinstance(model_name, str)
            or not model_name.strip()
        ):
            raise ValueError(
                "Model name must be nonempty."
            )

        self.model_name = model_name

        self.weights = resolve_project_path(weights)

        self.device = torch.device(device)

        self.model, self.checkpoint_metadata = (
            load_temporal_model(
                self.weights,
                self.device,
            )
        )

        self.hidden_channels = (
            self.model.gru.hid_ch
        )

        self.weights_sha256 = checkpoint_sha256(
            self.weights
        )

        self.parameter_count = sum(
            p.numel()
            for p in self.model.parameters()
        )

        self.reset()

    @classmethod
    def from_config(cls, config, model_name):
        """Construct an enabled temporal model."""

        validate_config(config)

        if model_name not in config["models"]:
            raise ValueError(
                f"Unknown model: {model_name}"
            )

        settings = config["models"][model_name]

        if not settings["enabled"]:
            raise ValueError(
                f"Model is disabled: {model_name}"
            )

        if settings["type"] != "temporal":
            raise ValueError(
                f"Not a temporal model: {model_name}"
            )

        return cls(
            model_name=model_name,
            weights=settings["weights"],
            device=get_device(config),
        )

    def reset(self):
        """Discard recurrent memory and frame identity."""

        self.hidden_state = None
        self.previous_video_id = None
        self.previous_frame_index = None

    def reset_recurrent_state(self):
        """Discard recurrent memory without resetting frame identity."""

        self.hidden_state = None

    def _validate_sequence(self, frame):

        if self.previous_video_id is None:

            if frame.frame_index != 1:
                raise ValueError(
                    "Inference must begin at frame 1."
                )

            return True

        if frame.video_id != self.previous_video_id:

            if frame.frame_index != 1:
                raise ValueError(
                    "New video must begin at frame 1."
                )

            return True

        expected = self.previous_frame_index + 1

        if frame.frame_index != expected:
            raise ValueError(
                f"Expected frame {expected}, "
                f"received {frame.frame_index}."
            )

        return False

    def _prepare_inputs(self, frame, motion):

        if not isinstance(frame, FrameSample):
            raise TypeError(
                "Expected a FrameSample."
            )

        if not isinstance(motion, MotionSample):
            raise TypeError(
                "Expected a MotionSample."
            )

        motion.validate_against(frame)

        new_video = self._validate_sequence(frame)

        rgb = frame.rgb.unsqueeze(0).to(
            device=self.device,
            dtype=torch.float32,
        )

        normalized = (
            rgb - self.model.mean
        ) / self.model.std

        flow = motion.feature_flow.unsqueeze(0).to(
            device=self.device,
            dtype=torch.float32,
        )

        reset = torch.tensor(
            [motion.should_reset],
            dtype=torch.bool,
            device=self.device,
        )

        previous_hidden = (
            None if new_video else self.hidden_state
        )

        return (
            normalized,
            flow,
            reset,
            previous_hidden,
        )

    @torch.inference_mode()
    def predict(self, frame, motion):
        """Predict one frame while retaining recurrent memory."""

        self.model.eval()

        (
            normalized,
            flow,
            reset,
            previous_hidden,
        ) = self._prepare_inputs(frame, motion)

        synchronize_device(self.device)

        start = time.perf_counter()

        features = self.model.spatial.encode(
            normalized
        )

        projected = self.model.proj_in(features)

        next_hidden = self.model.gru.step(
            projected,
            previous_hidden,
            flow,
            reset,
        )

        correction = self.model.proj_out(
            next_hidden
        )

        output = self.model.spatial.decode(
            features + correction,
            output_size=(
                MODEL_HEIGHT,
                MODEL_WIDTH,
            ),
        )

        synchronize_device(self.device)

        inference_ms = (
            time.perf_counter() - start
        ) * 1000.0

        expected_hidden_shape = (
            1,
            self.hidden_channels,
            *FEATURE_FLOW_SIZE,
        )

        if tuple(next_hidden.shape) != expected_hidden_shape:
            raise ValueError(
                "Unexpected recurrent hidden-state shape."
            )

        if next_hidden.dtype != torch.float32:
            raise ValueError(
                "Hidden state must use float32."
            )

        if not torch.isfinite(next_hidden).all().item():
            raise ValueError(
                "Nonfinite recurrent hidden state."
            )

        expected_output_shape = (
            1,
            1,
            MODEL_HEIGHT,
            MODEL_WIDTH,
        )

        if tuple(output.shape) != expected_output_shape:
            raise ValueError(
                "Unexpected temporal prediction shape."
            )

        prediction = PredictionSample(
            model_name=self.model_name,
            video_id=frame.video_id,
            frame_index=frame.frame_index,
            prediction=(
                output[0]
                .detach()
                .cpu()
                .contiguous()
            ),
            inference_ms=inference_ms,
        )

        prediction.validate_against(frame)

        # Commit recurrent state only after successful
        # prediction and contract validation.
        self.hidden_state = next_hidden.detach()

        self.previous_video_id = frame.video_id
        self.previous_frame_index = frame.frame_index

        return prediction

    def metadata(self):
        """Return serializable model and checkpoint metadata."""

        return {
            "model_name": self.model_name,
            "model_type": "temporal",
            "architecture": (
                "MobileNetV3-Small+MotionConvGRU"
            ),
            "weights": str(self.weights),
            "weights_sha256": self.weights_sha256,
            "weights_size_bytes": (
                self.weights.stat().st_size
            ),
            "parameter_count": self.parameter_count,
            "hidden_channels": self.hidden_channels,
            "hidden_state_shape": [
                1,
                self.hidden_channels,
                *FEATURE_FLOW_SIZE,
            ],
            "hidden_state_bytes": (
                self.hidden_channels
                * FEATURE_FLOW_SIZE[0]
                * FEATURE_FLOW_SIZE[1]
                * 4
            ),
            "device": str(self.device),
            "precision": "float32",
            "input_shape": [
                1, 3, MODEL_HEIGHT, MODEL_WIDTH
            ],
            "output_shape": [
                1, 1, MODEL_HEIGHT, MODEL_WIDTH
            ],
            "normalization_mean": (
                self.model.mean
                .detach()
                .cpu()
                .flatten()
                .tolist()
            ),
            "normalization_std": (
                self.model.std
                .detach()
                .cpu()
                .flatten()
                .tolist()
            ),
            "stateful": True,
            "continuous_video": True,
            "reset_at_video_start": True,
            "reset_on_detected_cut": True,
            "flow_direction": "current_to_previous",
            "shared_motion_input": True,
            "latency_scope": (
                "synchronized_model_forward"
            ),
            "output_postprocessing": "none",
            "source_commit": TEMPORAL_SOURCE_COMMIT,
            "checkpoint": dict(
                self.checkpoint_metadata
            ),
        }
