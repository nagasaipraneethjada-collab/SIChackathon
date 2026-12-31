
"""Main orchestration for common video saliency evaluation."""

from dataclasses import dataclass
from time import perf_counter

from evaluation.video.config import validate_config

from evaluation.video.runner_contracts import (
    RunnerSettings,
    EvaluationResult,
)

from evaluation.video.dhf1k_loader import (
    DHF1KSequentialLoader,
)

from evaluation.video.model_factory import (
    create_enabled_models,
)

from evaluation.video.motion_processor import (
    SharedMotionProcessor,
)

from evaluation.video.inference_engine import (
    ContinuousInferenceEngine,
)

from evaluation.video.fixation_preparation import (
    prepare_fixation_pool,
)

from evaluation.video.metric_integration import (
    MetricIntegrator,
)

from evaluation.video.aggregation_integration import (
    AggregationResult,
    aggregate_evaluation_results,
    resolve_comparison_pairs,
)


@dataclass
class EvaluationRun:
    """Completed evaluation and aggregation outputs."""

    evaluation: EvaluationResult

    aggregation: AggregationResult

    runtime_metadata: dict

    def validate(self):

        self.evaluation.validate_complete()

        self.aggregation.validate()

        return self


def run_evaluation(
    config,
    comparison_pairs=None,
    *,
    frame_source_factory=None,
    models=None,
    motion_processor=None,
    progress_callback=None,
):
    """Execute continuous multi-model video evaluation.

    Optional dependencies allow synthetic testing without
    requiring the full DHF1K dataset.

    The frame source factory must return a fresh iterable
    on every call, particularly when sAUC is enabled.
    """

    start = perf_counter()

    validate_config(
        config,
        check_weights=models is None,
    )

    settings = RunnerSettings.from_config(config)

    pairs = resolve_comparison_pairs(
        settings,
        comparison_pairs,
    )

    # Do not silently ignore unsupported metrics.
    if settings.scene_cut_recovery_enabled:

        raise NotImplementedError(
            "Scene-cut recovery orchestration "
            "is not implemented in this runner yet."
        )

    if (
        progress_callback is not None
        and not callable(progress_callback)
    ):

        raise TypeError(
            "progress_callback must be callable."
        )

    # -----------------------------------------
    # Dataset initialization
    # -----------------------------------------

    if frame_source_factory is None:

        loader = DHF1KSequentialLoader(config)

        frame_source_factory = lambda: iter(loader)

    elif not callable(frame_source_factory):

        raise TypeError(
            "frame_source_factory must be callable."
        )

    # -----------------------------------------
    # Model initialization
    # -----------------------------------------

    if models is None:

        models = create_enabled_models(config)

    if motion_processor is None:

        motion_processor = (
            SharedMotionProcessor.from_config(config)
        )

    engine = ContinuousInferenceEngine(
        settings=settings,
        models=models,
        motion_processor=motion_processor,
    )

    initialization_seconds = perf_counter() - start

    # -----------------------------------------
    # Shared fixation pool preparation
    # -----------------------------------------

    pool_start = perf_counter()

    pool_frames = (
        frame_source_factory()
        if settings.requires_fixation_pool
        else ()
    )

    pool, pool_metadata = prepare_fixation_pool(
        settings,
        pool_frames,
    )

    fixation_preparation_seconds = (
        perf_counter() - pool_start
    )

    integrator = MetricIntegrator(
        settings=settings,
        fixation_pool=pool,
    )

    # -----------------------------------------
    # Continuous evaluation
    # -----------------------------------------

    frame_records = []

    transition_records = []

    evaluation_start = perf_counter()

    source = iter(frame_source_factory())

    steps = engine.iterate(source)

    try:

        for step in steps:

            current_frames, current_transitions = (
                integrator.evaluate(step)
            )

            frame_records.extend(current_frames)

            transition_records.extend(
                current_transitions
            )

            if progress_callback is not None:

                progress_callback(
                    {
                        "video_id": step.frame.video_id,
                        "frame_index": step.frame.frame_index,
                        "processed_frames": (
                            engine.progress.total_frames
                        ),
                        "processed_videos": (
                            engine.progress.total_videos
                        ),
                        "frame_records": len(frame_records),
                        "transition_records": (
                            len(transition_records)
                        ),
                    }
                )

    finally:

        steps.close()

        close_source = getattr(source, "close", None)

        if callable(close_source):

            close_source()

    evaluation_seconds = (
        perf_counter() - evaluation_start
    )

    if not engine.completed or engine.failed:

        raise RuntimeError(
            "Inference engine did not complete successfully."
        )

    # -----------------------------------------
    # Complete evaluation validation
    # -----------------------------------------

    engine_metadata = engine.metadata()

    evaluation = EvaluationResult(
        settings=settings,
        progress=engine.progress,
        frame_records=frame_records,
        transition_records=transition_records,
        model_metadata=engine_metadata["models"],
        motion_metadata=engine_metadata["motion"],
        fixation_pool_metadata=pool_metadata,
    )

    evaluation.validate_complete()

    # -----------------------------------------
    # Combined aggregation
    # -----------------------------------------

    aggregation_start = perf_counter()

    aggregation = aggregate_evaluation_results(
        evaluation,
        comparison_pairs=pairs,
    )

    aggregation_seconds = (
        perf_counter() - aggregation_start
    )

    # -----------------------------------------
    # Runtime metadata
    # -----------------------------------------

    runtime_metadata = {
        "status": "completed",

        "recurrent_reset": (
            engine_metadata["recurrent_reset"]
        ),

        "initialization_seconds": (
            initialization_seconds
        ),

        "fixation_preparation_seconds": (
            fixation_preparation_seconds
        ),

        "evaluation_seconds": (
            evaluation_seconds
        ),

        "aggregation_seconds": (
            aggregation_seconds
        ),

        "total_seconds": perf_counter() - start,

        "processed_frames": (
            engine.progress.total_frames
        ),

        "processed_videos": (
            engine.progress.total_videos
        ),

        "processed_transitions": (
            engine.progress.total_transitions
        ),

        "frame_record_count": len(frame_records),

        "transition_record_count": (
            len(transition_records)
        ),

        "model_names": list(settings.model_names),

        "comparison_pairs": [
            list(pair) for pair in pairs
        ],

        "aggregation_table_count": (
            len(aggregation.tables(copy=False))
        ),
    }

    result = EvaluationRun(
        evaluation=evaluation,
        aggregation=aggregation,
        runtime_metadata=runtime_metadata,
    )

    return result.validate()
