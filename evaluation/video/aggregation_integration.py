
"""Unified aggregation outputs for common video evaluation."""

from dataclasses import dataclass, field

import pandas as pd

from evaluation.video import aggregation as frame_agg
from evaluation.video import comparison as frame_cmp

from evaluation.video import (
    temporal_aggregation as temporal_agg,
)

from evaluation.video import (
    temporal_comparison as temporal_cmp,
)


AGGREGATION_TABLE_SCHEMAS = {
    "frame_per_video": (
        frame_agg.PER_VIDEO_COLUMNS
    ),
    "frame_summary": (
        frame_agg.MODEL_SUMMARY_COLUMNS
    ),
    "frame_coverage": (
        frame_agg.COVERAGE_COLUMNS
    ),
    "frame_exclusions": (
        frame_agg.EXCLUSION_COLUMNS
    ),
    "frame_comparison": (
        frame_cmp.IMPROVEMENT_SUMMARY_COLUMNS
    ),
    "frame_comparison_coverage": (
        frame_cmp.COMPARISON_COVERAGE_COLUMNS
    ),
    "temporal_per_video": (
        temporal_agg.PER_VIDEO_COLUMNS
    ),
    "temporal_summary": (
        temporal_agg.SUMMARY_COLUMNS
    ),
    "temporal_exclusions": (
        temporal_agg.EXCLUSION_COLUMNS
    ),
    "temporal_comparison": (
        temporal_cmp.SUMMARY_COLUMNS
    ),
    "temporal_comparison_coverage": (
        temporal_cmp.COVERAGE_COLUMNS
    ),
}


FRAME_TABLE_NAMES = (
    "frame_per_video",
    "frame_summary",
    "frame_coverage",
    "frame_exclusions",
    "frame_comparison",
    "frame_comparison_coverage",
)


TEMPORAL_TABLE_NAMES = (
    "temporal_per_video",
    "temporal_summary",
    "temporal_exclusions",
    "temporal_comparison",
    "temporal_comparison_coverage",
)


AGGREGATION_TABLE_NAMES = (
    FRAME_TABLE_NAMES
    + TEMPORAL_TABLE_NAMES
)


def empty_aggregation_table(name):
    """Create an empty table with its canonical schema."""

    if name not in AGGREGATION_TABLE_SCHEMAS:

        raise ValueError(
            f"Unknown aggregation table: {name}"
        )

    return pd.DataFrame(
        columns=AGGREGATION_TABLE_SCHEMAS[name]
    )


def validate_aggregation_table(name, table):
    """Validate table type and exact column order."""

    if name not in AGGREGATION_TABLE_SCHEMAS:

        raise ValueError(
            f"Unknown aggregation table: {name}"
        )

    if not isinstance(table, pd.DataFrame):

        raise TypeError(
            f"{name} must be a pandas DataFrame."
        )

    expected = tuple(
        AGGREGATION_TABLE_SCHEMAS[name]
    )

    observed = tuple(table.columns)

    if observed != expected:

        raise ValueError(
            f"Invalid schema for {name}. "
            f"Expected {expected}, got {observed}."
        )

    return table


@dataclass
class AggregationResult:
    """Structured aggregation outputs from one evaluation."""

    frame_per_video: pd.DataFrame = field(
        default_factory=lambda:
        empty_aggregation_table("frame_per_video")
    )

    frame_summary: pd.DataFrame = field(
        default_factory=lambda:
        empty_aggregation_table("frame_summary")
    )

    frame_coverage: pd.DataFrame = field(
        default_factory=lambda:
        empty_aggregation_table("frame_coverage")
    )

    frame_exclusions: pd.DataFrame = field(
        default_factory=lambda:
        empty_aggregation_table("frame_exclusions")
    )

    frame_comparison: pd.DataFrame = field(
        default_factory=lambda:
        empty_aggregation_table("frame_comparison")
    )

    frame_comparison_coverage: pd.DataFrame = field(
        default_factory=lambda:
        empty_aggregation_table(
            "frame_comparison_coverage"
        )
    )

    temporal_per_video: pd.DataFrame = field(
        default_factory=lambda:
        empty_aggregation_table("temporal_per_video")
    )

    temporal_summary: pd.DataFrame = field(
        default_factory=lambda:
        empty_aggregation_table("temporal_summary")
    )

    temporal_exclusions: pd.DataFrame = field(
        default_factory=lambda:
        empty_aggregation_table("temporal_exclusions")
    )

    temporal_comparison: pd.DataFrame = field(
        default_factory=lambda:
        empty_aggregation_table("temporal_comparison")
    )

    temporal_comparison_coverage: pd.DataFrame = field(
        default_factory=lambda:
        empty_aggregation_table(
            "temporal_comparison_coverage"
        )
    )

    def validate(self):
        """Validate every aggregation output schema."""

        for name in AGGREGATION_TABLE_NAMES:

            validate_aggregation_table(
                name,
                getattr(self, name),
            )

        return self

    def tables(self, copy=True):
        """Return named aggregation tables."""

        if type(copy) is not bool:

            raise TypeError(
                "copy must be a boolean."
            )

        self.validate()

        return {
            name: (
                getattr(self, name).copy(deep=True)
                if copy
                else getattr(self, name)
            )
            for name in AGGREGATION_TABLE_NAMES
        }

    def row_counts(self):
        """Return the number of rows in each table."""

        self.validate()

        return {
            name: len(getattr(self, name))
            for name in AGGREGATION_TABLE_NAMES
        }

    def metadata(self):
        """Return serializable aggregation table metadata."""

        self.validate()

        return {
            "table_count": len(
                AGGREGATION_TABLE_NAMES
            ),
            "frame_table_count": len(
                FRAME_TABLE_NAMES
            ),
            "temporal_table_count": len(
                TEMPORAL_TABLE_NAMES
            ),
            "row_counts": self.row_counts(),
            "nonempty_tables": [
                name
                for name in AGGREGATION_TABLE_NAMES
                if not getattr(self, name).empty
            ],
            "empty_tables": [
                name
                for name in AGGREGATION_TABLE_NAMES
                if getattr(self, name).empty
            ],
            "column_counts": {
                name: len(
                    AGGREGATION_TABLE_SCHEMAS[name]
                )
                for name in AGGREGATION_TABLE_NAMES
            },
        }

def aggregate_frame_results(evaluation_result):
    """Aggregate frame records from a completed evaluation."""

    from evaluation.video.runner_contracts import (
        EvaluationResult,
    )

    if not isinstance(
        evaluation_result,
        EvaluationResult,
    ):

        raise TypeError(
            "evaluation_result must be an EvaluationResult."
        )

    evaluation_result.validate_complete()

    settings = evaluation_result.settings

    metric_names = frame_agg.validate_metric_names(
        settings.frame_metric_names
    )

    records = pd.DataFrame(
        evaluation_result.frame_records
    )

    records = frame_agg.validate_frame_records(
        records,
        metric_names,
    )

    per_video = frame_agg.aggregate_per_video(
        records,
        metric_names,
    )

    frame_weighted = (
        frame_agg.aggregate_frame_weighted(
            records,
            metric_names,
        )
    )

    video_weighted = (
        frame_agg.aggregate_video_weighted(
            records,
            metric_names,
        )
    )

    summary = pd.concat(
        [
            frame_weighted,
            video_weighted,
        ],
        ignore_index=True,
    )

    coverage = frame_agg.aggregate_coverage(
        records,
        metric_names,
    )

    exclusions = (
        frame_agg.aggregate_exclusion_reasons(
            records,
            metric_names,
        )
    )

    result = AggregationResult(
        frame_per_video=per_video,
        frame_summary=summary,
        frame_coverage=coverage,
        frame_exclusions=exclusions,
    )

    return result.validate()

def aggregate_temporal_results(evaluation_result):
    """Aggregate temporal records from a completed evaluation."""

    from evaluation.video.runner_contracts import (
        EvaluationResult,
    )

    if not isinstance(
        evaluation_result,
        EvaluationResult,
    ):

        raise TypeError(
            "evaluation_result must be an EvaluationResult."
        )

    evaluation_result.validate_complete()

    settings = evaluation_result.settings

    result = AggregationResult()

    # Temporal evaluation was not requested.

    if not settings.temporal_enabled:

        return result.validate()

    metric_names = temporal_agg.validate_metric_names(
        settings.temporal_metric_names
    )

    # A completed evaluation can legitimately contain
    # no transitions, for example one frame per video.

    if not evaluation_result.transition_records:

        return result.validate()

    records = pd.DataFrame(
        evaluation_result.transition_records
    )

    records = temporal_agg.validate_transition_records(
        records
    )

    result.temporal_per_video = (
        temporal_agg.aggregate_temporal_per_video(
            records,
            metric_names,
        )
    )

    result.temporal_summary = (
        temporal_agg.aggregate_temporal_summary(
            records,
            metric_names,
        )
    )

    result.temporal_exclusions = (
        temporal_agg.aggregate_temporal_exclusions(
            records
        )
    )

    return result.validate()

def resolve_comparison_pairs(
    settings,
    comparison_pairs=None,
):
    """Resolve ordered reference-candidate model pairs."""

    from evaluation.video.runner_contracts import (
        RunnerSettings,
    )

    if not isinstance(settings, RunnerSettings):

        raise TypeError(
            "settings must be RunnerSettings."
        )

    model_names = tuple(settings.model_names)

    if not model_names:

        raise ValueError(
            "At least one model is required."
        )

    if any(
        not isinstance(name, str)
        or not name.strip()
        for name in model_names
    ):

        raise ValueError(
            "Model names must be nonempty strings."
        )

    if len(set(model_names)) != len(model_names):

        raise ValueError(
            "Duplicate configured model names."
        )

    if comparison_pairs is None:

        reference = model_names[0]

        return tuple(
            (reference, candidate)
            for candidate in model_names[1:]
        )

    if not isinstance(
        comparison_pairs,
        (list, tuple),
    ):

        raise TypeError(
            "comparison_pairs must be a list or tuple."
        )

    resolved = []

    seen = set()

    for pair in comparison_pairs:

        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
        ):

            raise ValueError(
                "Each comparison pair must contain "
                "a reference and candidate model."
            )

        reference, candidate = pair

        if (
            not isinstance(reference, str)
            or not isinstance(candidate, str)
        ):

            raise TypeError(
                "Comparison model names must be strings."
            )

        if reference == candidate:

            raise ValueError(
                "A model cannot be compared with itself."
            )

        if (
            reference not in model_names
            or candidate not in model_names
        ):

            raise ValueError(
                f"Unknown comparison model pair: "
                f"{reference}, {candidate}"
            )

        identity = (reference, candidate)

        if identity in seen:

            raise ValueError(
                f"Duplicate comparison pair: {identity}"
            )

        seen.add(identity)

        resolved.append(identity)

    return tuple(resolved)

def aggregate_frame_comparisons(
    evaluation_result,
    comparison_pairs=None,
):
    """Generate paired frame metric comparisons."""

    from evaluation.video.runner_contracts import (
        EvaluationResult,
    )

    if not isinstance(
        evaluation_result,
        EvaluationResult,
    ):

        raise TypeError(
            "evaluation_result must be an EvaluationResult."
        )

    evaluation_result.validate_complete()

    settings = evaluation_result.settings

    pairs = resolve_comparison_pairs(
        settings,
        comparison_pairs,
    )

    metric_names = frame_agg.validate_metric_names(
        settings.frame_metric_names
    )

    records = frame_agg.validate_frame_records(
        pd.DataFrame(
            evaluation_result.frame_records
        ),
        metric_names,
    )

    result = AggregationResult()

    if not pairs:

        return result.validate()

    summaries = []

    coverage_tables = []

    for reference, candidate in pairs:

        frame_weighted = (
            frame_cmp.compare_frame_weighted(
                records,
                reference,
                candidate,
                metric_names,
            )
        )

        video_weighted = (
            frame_cmp.compare_video_weighted(
                records,
                reference,
                candidate,
                metric_names,
            )
        )

        paired_summary = pd.concat(
            [
                frame_weighted,
                video_weighted,
            ],
            ignore_index=True,
        )

        paired_summary = (
            frame_cmp.add_improvement_statistics(
                paired_summary
            )
        )

        summaries.append(paired_summary)

        coverage_tables.append(
            frame_cmp.compare_coverage(
                records,
                reference,
                candidate,
                metric_names,
            )
        )

    result.frame_comparison = pd.concat(
        summaries,
        ignore_index=True,
    )

    result.frame_comparison_coverage = pd.concat(
        coverage_tables,
        ignore_index=True,
    )

    return result.validate()

def aggregate_temporal_comparisons(
    evaluation_result,
    comparison_pairs=None,
):
    """Generate paired temporal metric comparisons."""

    from evaluation.video.runner_contracts import (
        EvaluationResult,
    )

    if not isinstance(
        evaluation_result,
        EvaluationResult,
    ):

        raise TypeError(
            "evaluation_result must be an EvaluationResult."
        )

    evaluation_result.validate_complete()

    settings = evaluation_result.settings

    pairs = resolve_comparison_pairs(
        settings,
        comparison_pairs,
    )

    result = AggregationResult()

    if not settings.temporal_enabled:

        return result.validate()

    metric_names = temporal_agg.validate_metric_names(
        settings.temporal_metric_names
    )

    if not evaluation_result.transition_records:

        return result.validate()

    records = temporal_agg.validate_transition_records(
        pd.DataFrame(
            evaluation_result.transition_records
        )
    )

    if not pairs:

        return result.validate()

    summaries = []

    coverage_tables = []

    for reference, candidate in pairs:

        summaries.append(
            temporal_cmp.compare_temporal_models(
                records,
                reference,
                candidate,
                metric_names,
            )
        )

        coverage_tables.append(
            temporal_cmp.compare_temporal_coverage(
                records,
                reference,
                candidate,
            )
        )

    result.temporal_comparison = pd.concat(
        summaries,
        ignore_index=True,
    )

    result.temporal_comparison_coverage = pd.concat(
        coverage_tables,
        ignore_index=True,
    )

    return result.validate()

def aggregate_evaluation_results(
    evaluation_result,
    comparison_pairs=None,
):
    """Generate all aggregation tables for a completed evaluation.

    Includes frame metrics, temporal metrics, coverage,
    exclusions and paired model comparisons.

    Parameters
    ----------
    evaluation_result:
        Completed EvaluationResult containing validated
        frame and transition records.

    comparison_pairs:
        Optional sequence of (reference, candidate) pairs.
        None compares the first configured model against
        each remaining model.
        An empty sequence disables model comparisons.

    Returns
    -------
    AggregationResult
        All eleven aggregation tables with stable schemas.
    """

    evaluation_result.validate_complete()

    pairs = resolve_comparison_pairs(
        evaluation_result.settings,
        comparison_pairs,
    )

    frame = aggregate_frame_results(
        evaluation_result
    )

    temporal = aggregate_temporal_results(
        evaluation_result
    )

    frame_comparisons = aggregate_frame_comparisons(
        evaluation_result,
        comparison_pairs=pairs,
    )

    temporal_comparisons = aggregate_temporal_comparisons(
        evaluation_result,
        comparison_pairs=pairs,
    )

    combined = AggregationResult(
        frame_per_video=frame.frame_per_video,
        frame_summary=frame.frame_summary,
        frame_coverage=frame.frame_coverage,
        frame_exclusions=frame.frame_exclusions,

        frame_comparison=(
            frame_comparisons.frame_comparison
        ),

        frame_comparison_coverage=(
            frame_comparisons.frame_comparison_coverage
        ),

        temporal_per_video=temporal.temporal_per_video,
        temporal_summary=temporal.temporal_summary,
        temporal_exclusions=temporal.temporal_exclusions,

        temporal_comparison=(
            temporal_comparisons.temporal_comparison
        ),

        temporal_comparison_coverage=(
            temporal_comparisons.temporal_comparison_coverage
        ),
    )

    return combined.validate()
