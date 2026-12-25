"""Spatial model inference adapter for common video evaluation."""

import hashlib
import time
from pathlib import Path

import torch

from models.spatial_model import SpatialSaliencyModel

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

from utils.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def synchronize_device(device):
    """Wait for outstanding accelerator operations."""

    device = torch.device(device)

    if device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def checkpoint_sha256(path):
    """Calculate checkpoint SHA256 without loading it into RAM."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_spatial_model(weights, device):
    """Load a complete spatial model from a plain state dictionary."""

    weights = Path(weights)

    if not weights.is_file():
        raise FileNotFoundError(
            f"Spatial checkpoint not found: {weights}"
        )

    state = torch.load(
        weights,
        map_location="cpu",
        weights_only=True,
    )

    if (
        not isinstance(state, dict)
        or not state
        or not all(
            isinstance(key, str)
            and isinstance(value, torch.Tensor)
            for key, value in state.items()
        )
    ):
        raise ValueError(
            "Expected a plain spatial model state dictionary."
        )

    model = SpatialSaliencyModel(pretrained=False)

    model.load_state_dict(state, strict=True)

    model.requires_grad_(False)

    model = model.to(
        device=device,
        dtype=torch.float32,
    )

    model.eval()

    return model


class SpatialInferenceAdapter:
    """Frame-independent spatial inference using trained weights."""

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
                "Model name must be a nonempty string."
            )

        self.model_name = model_name

        self.weights = resolve_project_path(weights)

        self.device = torch.device(device)

        if self.device.type not in (
            "cpu", "mps", "cuda"
        ):
            raise ValueError(
                f"Unsupported device: {self.device}"
            )

        if (
            self.device.type == "mps"
            and not torch.backends.mps.is_available()
        ):
            raise RuntimeError("MPS is unavailable.")

        if (
            self.device.type == "cuda"
            and not torch.cuda.is_available()
        ):
            raise RuntimeError("CUDA is unavailable.")

        self.model = load_spatial_model(
            self.weights,
            self.device,
        )

        self.mean = torch.tensor(
            IMAGENET_MEAN,
            dtype=torch.float32,
            device=self.device,
        ).view(1, 3, 1, 1)

        self.std = torch.tensor(
            IMAGENET_STD,
            dtype=torch.float32,
            device=self.device,
        ).view(1, 3, 1, 1)

        self.weights_sha256 = checkpoint_sha256(
            self.weights
        )

        self.parameter_count = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

    @classmethod
    def from_config(cls, config, model_name):
        """Create an enabled spatial model from evaluation settings."""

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

        if settings["type"] != "spatial":
            raise ValueError(
                f"Model is not spatial: {model_name}"
            )

        return cls(
            model_name=model_name,
            weights=settings["weights"],
            device=get_device(config),
        )

    def reset(self):
        """Spatial inference has no persistent temporal state."""

        return None

    def prepare_input(self, frame):
        """Transfer and normalize an already resized RGB frame."""

        if not isinstance(frame, FrameSample):
            raise TypeError("Expected a FrameSample.")

        frame.validate()

        rgb = frame.rgb.unsqueeze(0).to(
            device=self.device,
            dtype=torch.float32,
        )

        return (rgb - self.mean) / self.std

    @torch.inference_mode()
    def predict(self, frame):
        """Return a validated CPU prediction for one frame."""

        normalized = self.prepare_input(frame)

        self.model.eval()

        synchronize_device(self.device)

        start = time.perf_counter()

        output = self.model(normalized)

        synchronize_device(self.device)

        inference_ms = (
            time.perf_counter() - start
        ) * 1000.0

        expected_shape = (
            1, 1, MODEL_HEIGHT, MODEL_WIDTH
        )

        if tuple(output.shape) != expected_shape:
            raise ValueError(
                f"Unexpected spatial output shape: "
                f"{tuple(output.shape)}"
            )

        prediction = (
            output[0]
            .detach()
            .cpu()
            .contiguous()
        )

        sample = PredictionSample(
            model_name=self.model_name,
            video_id=frame.video_id,
            frame_index=frame.frame_index,
            prediction=prediction,
            inference_ms=float(inference_ms),
        )

        return sample.validate_against(frame)

    def metadata(self):
        """Return serializable model provenance."""

        return {
            "model_name": self.model_name,
            "model_type": "spatial",
            "architecture": "MobileNetV3-Small",
            "weights": str(self.weights),
            "weights_sha256": self.weights_sha256,
            "weights_size_bytes": self.weights.stat().st_size,
            "parameter_count": self.parameter_count,
            "device": str(self.device),
            "precision": "float32",
            "input_shape": [
                1, 3, MODEL_HEIGHT, MODEL_WIDTH
            ],
            "output_shape": [
                1, 1, MODEL_HEIGHT, MODEL_WIDTH
            ],
            "normalization_mean": list(IMAGENET_MEAN),
            "normalization_std": list(IMAGENET_STD),
            "stateful": False,
            "latency_scope": "synchronized_model_forward",
            "output_postprocessing": "none",
        }
