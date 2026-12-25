
"""Common inference interface and model adapter factory."""

from typing import Optional

from evaluation.video.config import (
    validate_config,
    get_enabled_models,
)

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample,
)

from evaluation.video.motion_contracts import (
    MotionSample,
)

from evaluation.video.spatial_adapter import (
    SpatialInferenceAdapter,
)

from evaluation.video.temporal_adapter import (
    TemporalInferenceAdapter,
)


SUPPORTED_MODEL_TYPES = (
    "spatial",
    "temporal",
)


class EvaluationModel:
    """Expose a common interface for supported adapters."""

    def __init__(
        self,
        model_name,
        model_type,
        adapter,
    ):

        if (
            not isinstance(model_name, str)
            or not model_name.strip()
        ):

            raise ValueError(
                "model_name must be a nonempty string."
            )

        if model_type not in SUPPORTED_MODEL_TYPES:

            raise ValueError(
                f"Unsupported model type: {model_type}"
            )

        expected_adapter = (
            SpatialInferenceAdapter
            if model_type == "spatial"
            else TemporalInferenceAdapter
        )

        if not isinstance(
            adapter,
            expected_adapter,
        ):

            raise TypeError(
                f"Model type {model_type!r} requires "
                f"{expected_adapter.__name__}."
            )

        if adapter.model_name != model_name:

            raise ValueError(
                "Model identity does not match "
                "the adapter identity."
            )

        self.model_name = model_name
        self.model_type = model_type
        self.adapter = adapter

    @property
    def stateful(self):

        return self.model_type == "temporal"

    @property
    def requires_motion(self):

        return self.model_type == "temporal"

    @property
    def device(self):

        return self.adapter.device

    @property
    def parameter_count(self):

        return self.adapter.parameter_count

    def reset(self):

        self.adapter.reset()

    def predict(
        self,
        frame: FrameSample,
        motion: Optional[MotionSample] = None,
    ) -> PredictionSample:

        if not isinstance(
            frame,
            FrameSample,
        ):

            raise TypeError(
                "frame must be a FrameSample."
            )

        frame.validate()

        if motion is not None:

            if not isinstance(
                motion,
                MotionSample,
            ):

                raise TypeError(
                    "motion must be a MotionSample."
                )

            motion.validate_against(frame)

        if self.requires_motion:

            if motion is None:

                raise ValueError(
                    f"Model {self.model_name!r} "
                    "requires shared motion inputs."
                )

            prediction = self.adapter.predict(
                frame,
                motion,
            )

        else:

            prediction = self.adapter.predict(
                frame
            )

        if not isinstance(
            prediction,
            PredictionSample,
        ):

            raise TypeError(
                "Adapter must return a PredictionSample."
            )

        prediction.validate_against(frame)

        if prediction.model_name != self.model_name:

            raise ValueError(
                "Prediction model identity mismatch."
            )

        return prediction

    def metadata(self):

        metadata = dict(
            self.adapter.metadata()
        )

        if (
            metadata.get("model_name")
            != self.model_name
        ):

            raise ValueError(
                "Adapter metadata identity mismatch."
            )

        if (
            metadata.get("model_type")
            != self.model_type
        ):

            raise ValueError(
                "Adapter metadata type mismatch."
            )

        if (
            metadata.get("stateful")
            is not self.stateful
        ):

            raise ValueError(
                "Adapter stateful metadata mismatch."
            )

        metadata["requires_motion"] = (
            self.requires_motion
        )

        metadata["common_model_interface"] = True

        return metadata


def create_model_adapter(
    config,
    model_name,
):

    """Initialize one enabled model from configuration."""

    validate_config(config)

    enabled_models = get_enabled_models(config)

    if model_name not in config["models"]:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    if model_name not in enabled_models:

        raise ValueError(
            f"Model is disabled: {model_name}"
        )

    settings = enabled_models[model_name]

    model_type = settings["type"]

    if model_type == "spatial":

        adapter = (
            SpatialInferenceAdapter.from_config(
                config,
                model_name,
            )
        )

    elif model_type == "temporal":

        adapter = (
            TemporalInferenceAdapter.from_config(
                config,
                model_name,
            )
        )

    else:

        raise ValueError(
            f"Unsupported model type: {model_type}"
        )

    return EvaluationModel(
        model_name=model_name,
        model_type=model_type,
        adapter=adapter,
    )


def create_enabled_models(config):

    """Initialize enabled models in configuration order."""

    validate_config(config)

    enabled_models = get_enabled_models(config)

    if not enabled_models:

        raise ValueError(
            "No enabled evaluation models."
        )

    models = {}

    for model_name in enabled_models:

        models[model_name] = (
            create_model_adapter(
                config,
                model_name,
            )
        )

    return models
