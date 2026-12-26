
"""Continuous shared-motion multi-model inference."""

from dataclasses import dataclass

from evaluation.video.reset_policy import (
    RecurrentResetPolicy,
)
from collections.abc import Mapping

from evaluation.video.contracts import (
    FrameSample,
    PredictionSample,
)

from evaluation.video.motion_contracts import (
    MotionSample,
)

from evaluation.video.motion_processor import (
    SharedMotionProcessor,
)

from evaluation.video.model_factory import (
    EvaluationModel,
)

from evaluation.video.runner_contracts import (
    RunnerSettings,
    RunnerProgress,
)


@dataclass
class InferenceStep:
    """Predictions produced for one shared input frame."""

    frame: FrameSample

    motion: MotionSample

    predictions: dict[str, PredictionSample]

    previous_frame: FrameSample | None

    previous_predictions: dict[str, PredictionSample]

    recurrent_reset_reason: str | None = None

    @property
    def has_previous_frame(self):

        return self.previous_frame is not None

    @property
    def is_scene_cut(self):

        return self.frame.is_scene_cut

    @property
    def is_first_frame(self):

        return self.frame.is_first_frame


class ContinuousInferenceEngine:
    """Evaluate enabled models in continuous video order.

    Each frame is processed by one shared motion processor.

    Every model receives the same frame and motion sample.

    Previous predictions are retained for one transition.
    """

    def __init__(
        self,
        settings,
        models,
        motion_processor,
    ):

        if not isinstance(settings, RunnerSettings):

            raise TypeError(
                "settings must be RunnerSettings."
            )

        if not isinstance(models, Mapping):

            raise TypeError(
                "models must be a mapping."
            )

        if tuple(models) != settings.model_names:

            raise ValueError(
                "Model selection or order mismatch."
            )

        for name, model in models.items():

            if not isinstance(model, EvaluationModel):

                raise TypeError(
                    f"Invalid model adapter: {name}"
                )

            if model.model_name != name:

                raise ValueError(
                    f"Model identity mismatch: {name}"
                )

        if not isinstance(
            motion_processor,
            SharedMotionProcessor,
        ):

            raise TypeError(
                "Invalid shared motion processor."
            )

        self.settings = settings

        self.models = dict(models)

        self.motion_processor = motion_processor

        self.reset_policy = RecurrentResetPolicy(
            settings.reset_every_frames
        )

        self.has_stateful_models = any(
            model.stateful
            for model in self.models.values()
        )

        self.reset()

    def reset(self):

        """Reset all state before a new evaluation run."""

        self.motion_processor.reset()

        self.reset_policy.reset()

        for model in self.models.values():

            model.reset()

        self.progress = RunnerProgress(
            self.settings
        )

        self.previous_frame = None

        self.previous_predictions = {}

        self.failed = False

        self.completed = False

    def _validate_input(self, frame):

        if not isinstance(frame, FrameSample):

            raise TypeError(
                "frame must be a FrameSample."
            )

        frame.validate()

        if frame.is_scene_cut:

            raise ValueError(
                "Input scene cuts must be assigned "
                "by the shared motion processor."
            )

        if frame.video_id not in self.settings.video_ids:

            raise ValueError(
                "Unexpected video identity."
            )

        limit = self.settings.max_frames_per_video

        if limit is not None:

            if frame.frame_index > limit:

                raise ValueError(
                    "Configured frame limit exceeded."
                )

        if (
            frame.video_id
            != self.progress.current_video_id
        ):

            if frame.video_id in self.progress.frames_per_video:

                raise ValueError(
                    "Previously processed video revisited."
                )

            position = self.progress.total_videos

            if position >= len(self.settings.video_ids):

                raise ValueError(
                    "Unexpected additional video."
                )

            expected_video = (
                self.settings.video_ids[position]
            )

            if frame.video_id != expected_video:

                raise ValueError(
                    "Video order mismatch."
                )

            if frame.frame_index != 1:

                raise ValueError(
                    "New video must start at frame 1."
                )

        else:

            expected_index = (
                self.progress.current_frame_index + 1
            )

            if frame.frame_index != expected_index:

                raise ValueError(
                    "Nonconsecutive frame sequence."
                )

    def process(self, frame):

        """Process one frame and return all predictions."""

        if self.failed:

            raise RuntimeError(
                "Engine failed. Reset before reuse."
            )

        if self.completed:

            raise RuntimeError(
                "Evaluation already completed."
            )

        self._validate_input(frame)

        new_video = (
            frame.video_id
            != self.progress.current_video_id
        )

        previous_frame = (
            None
            if new_video
            else self.previous_frame
        )

        previous_predictions = (
            {}
            if new_video
            else dict(self.previous_predictions)
        )

        try:

            if new_video:

                for model in self.models.values():

                    model.reset()

            updated_frame, motion = (
                self.motion_processor.process(frame)
            )

            motion.validate_against(updated_frame)

            reset_reason = (
                self.reset_policy.reason(updated_frame)
                if self.has_stateful_models
                else None
            )

            predictions = {}

            for name, model in self.models.items():

                if (
                    reset_reason == "periodic"
                    and model.stateful
                ):
                    model.adapter.reset_recurrent_state()

                prediction = model.predict(
                    updated_frame,
                    motion,
                )

                prediction.validate_against(
                    updated_frame
                )

                if prediction.model_name != name:

                    raise ValueError(
                        "Prediction model identity mismatch."
                    )

                predictions[name] = prediction

            self.progress.observe(updated_frame)

            if self.has_stateful_models:
                self.reset_policy.observe(
                    updated_frame,
                    reset_reason,
                )

            step = InferenceStep(
                frame=updated_frame,
                motion=motion,
                predictions=predictions,
                previous_frame=previous_frame,
                previous_predictions=previous_predictions,
                recurrent_reset_reason=reset_reason,
            )

            self.previous_frame = updated_frame

            self.previous_predictions = dict(
                predictions
            )

            return step

        except Exception:

            self.failed = True

            raise

    def iterate(self, frames):

        """Yield predictions without storing all frames."""

        if self.failed or self.completed:

            raise RuntimeError(
                "Reset engine before starting another run."
            )

        if self.progress.total_frames != 0:

            raise RuntimeError(
                "Iteration requires a fresh engine."
            )

        try:

            for frame in frames:

                yield self.process(frame)

            self.progress.validate_complete()

            self.completed = True

        except Exception:

            self.failed = True

            raise

    def metadata(self):

        return {
            "progress": self.progress.metadata(),
            "completed": self.completed,
            "failed": self.failed,
            "models": {
                name: model.metadata()
                for name, model in self.models.items()
            },
            "motion": self.motion_processor.metadata(),

            "recurrent_reset": {
                **self.reset_policy.metadata(),
                "has_stateful_models": self.has_stateful_models,
            },
        }
