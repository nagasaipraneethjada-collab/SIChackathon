
"""Integrate frame and transition metrics with inference."""

from evaluation.video.contracts import (
    TransitionSample,
)

from evaluation.video.inference_engine import (
    InferenceStep,
)

from evaluation.video.runner_contracts import (
    RunnerSettings,
)

from evaluation.video.fixation_pool import (
    VideoFixationPool,
)

from evaluation.video.records import (
    build_unified_frame_record,
    UNIFIED_FRAME_RECORD_COLUMNS,
)

from evaluation.video.transition_records import (
    build_transition_record,
)


class MetricIntegrator:
    """Convert shared inference steps into metric records."""

    def __init__(
        self,
        settings,
        fixation_pool=None,
    ):

        if not isinstance(settings, RunnerSettings):

            raise TypeError(
                "settings must be RunnerSettings."
            )

        if settings.requires_fixation_pool:

            if not isinstance(
                fixation_pool,
                VideoFixationPool,
            ):

                raise TypeError(
                    "sAUC requires a fixation pool."
                )

            if not fixation_pool.finalized:

                raise ValueError(
                    "Fixation pool must be finalized."
                )

        elif fixation_pool is not None:

            raise ValueError(
                "Unexpected fixation pool."
            )

        self.settings = settings

        self.fixation_pool = fixation_pool

    def validate_step(self, step):

        if not isinstance(step, InferenceStep):

            raise TypeError(
                "step must be an InferenceStep."
            )

        frame = step.frame

        frame.validate()

        step.motion.validate_against(frame)

        if frame.video_id not in self.settings.video_ids:

            raise ValueError(
                "Unexpected video identity."
            )

        if tuple(step.predictions) != self.settings.model_names:

            raise ValueError(
                "Prediction model selection mismatch."
            )

        for name, prediction in step.predictions.items():

            prediction.validate_against(frame)

            if prediction.model_name != name:

                raise ValueError(
                    "Prediction model identity mismatch."
                )

        if frame.is_first_frame:

            if step.previous_frame is not None:

                raise ValueError(
                    "First frame cannot have history."
                )

            if step.previous_predictions:

                raise ValueError(
                    "First frame cannot have "
                    "previous predictions."
                )

        else:

            if step.previous_frame is None:

                raise ValueError(
                    "Previous frame is missing."
                )

            previous = step.previous_frame

            previous.validate()

            if previous.video_id != frame.video_id:

                raise ValueError(
                    "Cross-video transition rejected."
                )

            if previous.frame_index != frame.frame_index - 1:

                raise ValueError(
                    "Nonconsecutive transition rejected."
                )

            if (
                tuple(step.previous_predictions)
                != self.settings.model_names
            ):

                raise ValueError(
                    "Previous model selection mismatch."
                )

            for name, prediction in (
                step.previous_predictions.items()
            ):

                prediction.validate_against(previous)

                if prediction.model_name != name:

                    raise ValueError(
                        "Previous prediction identity mismatch."
                    )

        return step

    def build_frame_records(self, step):

        records = []

        for name in self.settings.model_names:

            prediction = step.predictions[name]

            record = build_unified_frame_record(
                frame=step.frame,
                prediction=prediction,
                spatial_metric_names=(
                    self.settings.spatial_metric_names
                ),
                fixation_metric_names=(
                    self.settings.fixation_metric_names
                ),
                fixation_pool=self.fixation_pool,
                sauc_repetitions=(
                    self.settings.sauc_repetitions
                ),
                sauc_seed=self.settings.sauc_seed,
            )

            if set(record) != set(
                UNIFIED_FRAME_RECORD_COLUMNS
            ):

                raise RuntimeError(
                    "Unexpected frame record schema."
                )

            records.append(record)

        return records

    def build_transition_records(self, step):

        if not self.settings.temporal_metric_names:

            return []

        if not step.has_previous_frame:

            return []

        records = []

        for name in self.settings.model_names:

            transition = TransitionSample(
                previous=(
                    step.previous_predictions[name]
                ),
                current=step.predictions[name],
                flow=step.motion.evaluation_flow,
                is_scene_cut=step.is_scene_cut,
                flow_direction=(
                    step.motion.flow_direction
                ),
            )

            transition.validate()

            record = build_transition_record(
                transition=transition,
                previous_frame=step.previous_frame,
                current_frame=step.frame,
                occ_thr=(
                    self.settings.photometric_threshold
                ),
                epsilon=(
                    self.settings.normalization_epsilon
                ),
                min_valid_pixels=(
                    self.settings.min_valid_pixels
                ),
                compute_tcc=any(
                    name in self.settings.temporal_metric_names
                    for name in ("tcc", "gt_tcc")
                ),
            )

            records.append(record)

        return records

    def evaluate(self, step):

        """Return frame records and transition records."""

        self.validate_step(step)

        frame_records = self.build_frame_records(
            step
        )

        transition_records = (
            self.build_transition_records(step)
        )

        expected_frames = len(
            self.settings.model_names
        )

        expected_transitions = (
            expected_frames
            if (
                self.settings.temporal_metric_names
                and step.has_previous_frame
            )
            else 0
        )

        if len(frame_records) != expected_frames:

            raise RuntimeError(
                "Frame record count mismatch."
            )

        if (
            len(transition_records)
            != expected_transitions
        ):

            raise RuntimeError(
                "Transition record count mismatch."
            )

        return frame_records, transition_records
