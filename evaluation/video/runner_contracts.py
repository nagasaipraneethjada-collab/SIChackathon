
"""Settings, progress and result contracts for video evaluation."""

from dataclasses import dataclass, field

from evaluation.video.config import (
    validate_config,
    get_enabled_models,
    get_video_ids,
)

from evaluation.video.contracts import FrameSample


@dataclass(frozen=True)
class RunnerSettings:
    """Immutable settings used by the evaluation runner."""

    model_names: tuple[str, ...]
    video_ids: tuple[int, ...]

    spatial_metric_names: tuple[str, ...]
    fixation_metric_names: tuple[str, ...]
    temporal_metric_names: tuple[str, ...]

    sauc_repetitions: int
    sauc_seed: int

    photometric_threshold: float
    normalization_epsilon: float
    min_valid_pixels: int

    scene_cut_recovery_enabled: bool
    max_frames_per_video: int | None
    reset_every_frames: int | None = None

    @property
    def frame_metric_names(self):

        return (
            self.spatial_metric_names
            + self.fixation_metric_names
        )

    @property
    def requires_fixation_pool(self):

        return "sauc" in self.fixation_metric_names

    @property
    def temporal_enabled(self):

        return bool(self.temporal_metric_names)

    @classmethod
    def from_config(cls, config):

        validate_config(
            config,
            check_weights=False,
        )

        metrics = config["metrics"]

        fixation = metrics["fixation"]

        temporal = metrics["temporal"]

        video_ids = get_video_ids(config)

        max_videos = config["dataset"]["max_videos"]

        if max_videos is not None:

            video_ids = video_ids[:max_videos]

        return cls(
            model_names=tuple(
                get_enabled_models(config)
            ),
            video_ids=tuple(video_ids),
            spatial_metric_names=tuple(
                metrics["spatial"]["names"]
            ),
            fixation_metric_names=(
                tuple(fixation["names"])
                if fixation["enabled"]
                else ()
            ),
            temporal_metric_names=(
                tuple(temporal["names"])
                if temporal["enabled"]
                else ()
            ),
            sauc_repetitions=(
                fixation["sauc"]["repetitions"]
            ),
            sauc_seed=fixation["sauc"]["seed"],
            photometric_threshold=(
                temporal["photometric_threshold"]
            ),
            normalization_epsilon=(
                temporal["normalization_epsilon"]
            ),
            min_valid_pixels=(
                temporal["min_valid_pixels"]
            ),
            scene_cut_recovery_enabled=(
                metrics["scene_cut"]["enabled"]
            ),
            max_frames_per_video=(
                config["dataset"]["max_frames_per_video"]
            ),
            reset_every_frames=(
                config["inference"].get("reset_every_frames")
            ),
        )


@dataclass
class RunnerProgress:
    """Track sequential frame coverage and scene cuts."""

    settings: RunnerSettings

    frames_per_video: dict[int, int] = field(
        default_factory=dict,
        init=False,
    )

    scene_cuts_per_video: dict[int, int] = field(
        default_factory=dict,
        init=False,
    )

    current_video_id: int | None = field(
        default=None,
        init=False,
    )

    current_frame_index: int | None = field(
        default=None,
        init=False,
    )

    @property
    def total_frames(self):

        return sum(self.frames_per_video.values())

    @property
    def total_videos(self):

        return len(self.frames_per_video)

    @property
    def total_scene_cuts(self):

        return sum(
            self.scene_cuts_per_video.values()
        )

    @property
    def total_transitions(self):

        return self.total_frames - self.total_videos

    @property
    def expected_frame_records(self):

        return (
            self.total_frames
            * len(self.settings.model_names)
        )

    @property
    def expected_transition_records(self):

        if not self.settings.temporal_enabled:

            return 0

        return (
            self.total_transitions
            * len(self.settings.model_names)
        )

    def observe(self, frame):

        if not isinstance(frame, FrameSample):

            raise TypeError(
                "frame must be a FrameSample."
            )

        frame.validate()

        video_id = frame.video_id

        frame_index = frame.frame_index

        if video_id not in self.settings.video_ids:

            raise ValueError(
                f"Unexpected video: {video_id}"
            )

        if (
            self.settings.max_frames_per_video
            is not None
            and frame_index
            > self.settings.max_frames_per_video
        ):

            raise ValueError(
                "Configured frame limit exceeded."
            )

        new_video = (
            video_id != self.current_video_id
        )

        if new_video:

            if video_id in self.frames_per_video:

                raise ValueError(
                    "Previously processed video revisited."
                )

            position = self.total_videos

            expected_video = (
                self.settings.video_ids[position]
            )

            if video_id != expected_video:

                raise ValueError(
                    "Video order mismatch."
                )

            if frame_index != 1:

                raise ValueError(
                    "A new video must start at frame 1."
                )

            if frame.is_scene_cut:

                raise ValueError(
                    "First frame cannot be a scene cut."
                )

        else:

            if (
                frame_index
                != self.current_frame_index + 1
            ):

                raise ValueError(
                    "Nonconsecutive frame sequence."
                )

        if new_video:

            self.frames_per_video[video_id] = 0

            self.scene_cuts_per_video[video_id] = 0

        self.frames_per_video[video_id] += 1

        if frame.is_scene_cut:

            self.scene_cuts_per_video[video_id] += 1

        self.current_video_id = video_id

        self.current_frame_index = frame_index

    def validate_complete(self):

        if (
            tuple(self.frames_per_video)
            != self.settings.video_ids
        ):

            raise ValueError(
                "Not all selected videos were processed."
            )

        if self.total_frames == 0:

            raise ValueError(
                "Evaluation contains no frames."
            )

        return self

    def metadata(self):

        return {
            "total_frames": self.total_frames,
            "total_videos": self.total_videos,
            "total_transitions": self.total_transitions,
            "total_scene_cuts": self.total_scene_cuts,
            "frames_per_video": dict(
                self.frames_per_video
            ),
            "scene_cuts_per_video": dict(
                self.scene_cuts_per_video
            ),
            "expected_frame_records": (
                self.expected_frame_records
            ),
            "expected_transition_records": (
                self.expected_transition_records
            ),
        }


@dataclass
class EvaluationResult:
    """Collected records from one evaluation run."""

    settings: RunnerSettings
    progress: RunnerProgress

    frame_records: list[dict] = field(
        default_factory=list
    )

    transition_records: list[dict] = field(
        default_factory=list
    )

    model_metadata: dict = field(
        default_factory=dict
    )

    motion_metadata: dict = field(
        default_factory=dict
    )

    fixation_pool_metadata: dict = field(
        default_factory=dict
    )


    def validate_complete(self):
        """Validate complete frame and transition coverage."""

        from evaluation.video.records import (
            UNIFIED_FRAME_RECORD_COLUMNS,
        )

        from evaluation.video.transition_records import (
            TRANSITION_RECORD_COLUMNS,
        )

        if self.progress.settings != self.settings:

            raise ValueError(
                "Progress settings mismatch."
            )

        self.progress.validate_complete()

        if (
            len(self.frame_records)
            != self.progress.expected_frame_records
        ):

            raise ValueError(
                "Frame record count mismatch."
            )

        if (
            len(self.transition_records)
            != self.progress.expected_transition_records
        ):

            raise ValueError(
                "Transition record count mismatch."
            )

        expected_models = set(
            self.settings.model_names
        )

        if set(self.model_metadata) != expected_models:

            raise ValueError(
                "Model metadata coverage mismatch."
            )

        # -----------------------------------------
        # Exact frame identity coverage
        # -----------------------------------------

        expected_frames = {
            (model_name, video_id, frame_index)
            for model_name in self.settings.model_names
            for video_id, count
            in self.progress.frames_per_video.items()
            for frame_index in range(1, count + 1)
        }

        observed_frames = set()

        frame_schema = set(
            UNIFIED_FRAME_RECORD_COLUMNS
        )

        for record in self.frame_records:

            if not isinstance(record, dict):

                raise TypeError(
                    "Each frame record must be a dictionary."
                )

            if set(record) != frame_schema:

                raise ValueError(
                    "Invalid frame record schema."
                )

            model_name = record["model_name"]

            video_id = record["video_id"]

            frame_index = record["frame_index"]

            if (
                not isinstance(model_name, str)
                or type(video_id) is not int
                or type(frame_index) is not int
            ):

                raise ValueError(
                    "Invalid frame identity types."
                )

            identity = (
                model_name,
                video_id,
                frame_index,
            )

            if identity in observed_frames:

                raise ValueError(
                    f"Duplicate frame record: {identity}"
                )

            observed_frames.add(identity)

        if observed_frames != expected_frames:

            raise ValueError(
                "Frame identity coverage mismatch."
            )

        # -----------------------------------------
        # Exact transition identity coverage
        # -----------------------------------------

        expected_transitions = set()

        if self.settings.temporal_enabled:

            expected_transitions = {
                (
                    model_name,
                    video_id,
                    current_index - 1,
                    current_index,
                )
                for model_name in self.settings.model_names
                for video_id, count
                in self.progress.frames_per_video.items()
                for current_index in range(2, count + 1)
            }

        observed_transitions = set()

        transition_schema = set(
            TRANSITION_RECORD_COLUMNS
        )

        for record in self.transition_records:

            if not isinstance(record, dict):

                raise TypeError(
                    "Each transition record must be a dictionary."
                )

            if set(record) != transition_schema:

                raise ValueError(
                    "Invalid transition record schema."
                )

            model_name = record["model_name"]

            video_id = record["video_id"]

            previous_index = record[
                "previous_frame_index"
            ]

            current_index = record[
                "current_frame_index"
            ]

            if (
                not isinstance(model_name, str)
                or type(video_id) is not int
                or type(previous_index) is not int
                or type(current_index) is not int
            ):

                raise ValueError(
                    "Invalid transition identity types."
                )

            if (
                previous_index < 1
                or current_index != previous_index + 1
            ):

                raise ValueError(
                    "Transition frame indices must be "
                    "positive and consecutive."
                )

            identity = (
                model_name,
                video_id,
                previous_index,
                current_index,
            )

            if identity in observed_transitions:

                raise ValueError(
                    f"Duplicate transition record: {identity}"
                )



            observed_transitions.add(identity)

        if observed_transitions != expected_transitions:

            raise ValueError(
                "Transition identity coverage mismatch."
            )

        from evaluation.video.metadata_validation import (
            validate_evaluation_metadata,
        )

        validate_evaluation_metadata(
            self.frame_records,
            self.transition_records,
            self.progress,
        )

        from evaluation.video.pool_validation import (
            validate_fixation_pool_coverage,
        )

        validate_fixation_pool_coverage(self)

        return self
