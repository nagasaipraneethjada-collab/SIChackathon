"""Structured scene-cut recovery records and summaries."""

import math
import numbers

import numpy as np
import pandas as pd

from evaluation.video.scene_cut_recovery import (
    RECOVERY_RESULT_FIELDS,
    validate_recovery_parameters,
    DEFAULT_EPSILON,
)

from evaluation.video.temporal_aggregation import (
    require,
    is_missing,
    is_integer,
    is_boolean,
    finite_number,
)


RECOVERY_RECORD_COLUMNS = (
    "model_name",
    "cut_id",
) + RECOVERY_RESULT_FIELDS


PROTOCOL_COLUMNS = (
    "tolerance",
    "consecutive_matches",
    "target_frames",
)


RECOVERY_SUMMARY_COLUMNS = (
    "model_name",
    *PROTOCOL_COLUMNS,
    "total_cuts",
    "evaluable_cuts",
    "recovered_cuts",
    "not_recovered_cuts",
    "insufficient_observation_cuts",
    "recovery_rate",
    "mean_recovery_frames",
    "std_recovery_frames",
    "median_recovery_frames",
    "min_recovery_frames",
    "max_recovery_frames",
    "target_successes",
    "target_failures",
    "target_unknown",
    "target_success_rate",
    "target_coverage",
)


def integer_like(value):
    """Accept integer-valued CSV numbers, excluding booleans."""

    return (
        finite_number(value)
        and float(value).is_integer()
    )


def validate_recovery_record(record):
    """Validate recovery metadata and outcome consistency."""

    require(
        set(record) == set(RECOVERY_RECORD_COLUMNS),
        "Unexpected recovery record schema.",
    )

    for key in ("model_name", "cut_id"):
        value = record[key]

        require(
            isinstance(value, str) and bool(value.strip()),
            f"Invalid {key}.",
        )

    tolerance = record["tolerance"]
    consecutive = record["consecutive_matches"]
    target = record["target_frames"]
    observed = record["observed_frames"]

    validate_recovery_parameters(
        tolerance,
        consecutive,
        target,
        DEFAULT_EPSILON,
    )

    require(
        is_integer(observed) and observed >= 0,
        "Invalid observation count.",
    )

    status = record["recovery_status"]
    recovery = record["recovery_frames"]
    confirmation = record["confirmation_frame_offset"]
    target_met = record["target_met"]

    require(
        status in (
            "recovered",
            "not_recovered",
            "insufficient_observation",
        ),
        "Unknown recovery status.",
    )

    for key in (
        "initial_error",
        "mean_error",
        "final_error",
    ):
        value = record[key]

        if observed == 0:
            require(
                is_missing(value),
                "Empty observation contains error values.",
            )
        else:
            require(
                finite_number(value) and value >= 0,
                f"Invalid {key}.",
            )

    if status == "recovered":
        require(
            integer_like(recovery)
            and recovery >= 0,
            "Invalid recovery frame offset.",
        )

        require(
            integer_like(confirmation)
            and confirmation == recovery + consecutive - 1,
            "Incorrect confirmation offset.",
        )

        require(
            confirmation < observed,
            "Recovery confirmation exceeds observation.",
        )

        require(
            is_boolean(target_met)
            and bool(target_met) == (recovery <= target),
            "Incorrect target outcome.",
        )

    else:
        require(
            is_missing(recovery)
            and is_missing(confirmation),
            "Unrecovered cut contains recovery offsets.",
        )

        if status == "insufficient_observation":
            require(
                observed < consecutive,
                "Incorrect insufficient-observation status.",
            )

            require(
                is_missing(target_met),
                "Insufficient observation has target outcome.",
            )

        else:
            require(
                observed >= consecutive,
                "Observation too short for this status.",
            )

            if observed >= target + consecutive:
                require(
                    is_boolean(target_met)
                    and not bool(target_met),
                    "Expected confirmed target failure.",
                )
            else:
                require(
                    is_missing(target_met),
                    "Target outcome must remain unknown.",
                )

    return record


def build_recovery_record(model_name, cut_id, result):
    """Attach stable cut identity to a recovery result."""

    require(
        isinstance(result, dict)
        and set(result) == set(RECOVERY_RESULT_FIELDS),
        "Invalid recovery result fields.",
    )

    record = {
        "model_name": model_name,
        "cut_id": cut_id,
    }

    record.update({
        key: result[key]
        for key in RECOVERY_RESULT_FIELDS
    })

    validate_recovery_record(record)

    return record


def validate_recovery_records(records):
    """Validate a collection of recovery records."""

    if isinstance(records, pd.DataFrame):
        df = records.copy(deep=True)

    elif isinstance(records, (list, tuple)):
        require(bool(records), "No recovery records.")

        for record in records:
            require(
                isinstance(record, dict)
                and set(record) == set(RECOVERY_RECORD_COLUMNS),
                "Invalid recovery record schema.",
            )

        df = pd.DataFrame(records)

    else:
        raise TypeError("Unsupported recovery records.")

    require(not df.empty, "No recovery records.")
    require(df.columns.is_unique, "Duplicate columns.")

    require(
        set(df.columns) == set(RECOVERY_RECORD_COLUMNS),
        "Unexpected recovery table schema.",
    )

    df = df.loc[:, list(RECOVERY_RECORD_COLUMNS)]

    for record in df.to_dict(orient="records"):
        validate_recovery_record(record)

    identity = [
        "model_name",
        "cut_id",
        *PROTOCOL_COLUMNS,
    ]

    require(
        not df.duplicated(subset=identity).any(),
        "Duplicate recovery record identity.",
    )

    return df.reset_index(drop=True)


def safe_fraction(numerator, denominator):
    return (
        numerator / denominator
        if denominator
        else float("nan")
    )


def aggregate_recovery_summary(records):
    """Summarize cuts without hiding failures or unknown outcomes."""

    df = validate_recovery_records(records)
    rows = []

    group_columns = [
        "model_name",
        *PROTOCOL_COLUMNS,
    ]

    for keys, group in df.groupby(
        group_columns,
        sort=True,
    ):
        recovered = group["recovery_status"].eq(
            "recovered"
        )

        not_recovered = group["recovery_status"].eq(
            "not_recovered"
        )

        insufficient = group["recovery_status"].eq(
            "insufficient_observation"
        )

        total = len(group)

        n_recovered = int(recovered.sum())
        n_not_recovered = int(not_recovered.sum())
        n_insufficient = int(insufficient.sum())

        evaluable = n_recovered + n_not_recovered

        values = group.loc[
            recovered,
            "recovery_frames",
        ].to_numpy(dtype=np.float64)

        outcomes = group["target_met"].tolist()

        successes = sum(
            is_boolean(v) and bool(v)
            for v in outcomes
        )

        failures = sum(
            is_boolean(v) and not bool(v)
            for v in outcomes
        )

        known = successes + failures
        unknown = total - known

        nan = float("nan")

        row = dict(zip(group_columns, keys))

        row.update({
            "total_cuts": total,
            "evaluable_cuts": evaluable,
            "recovered_cuts": n_recovered,
            "not_recovered_cuts": n_not_recovered,
            "insufficient_observation_cuts": n_insufficient,
            "recovery_rate": safe_fraction(
                n_recovered, evaluable
            ),
            "mean_recovery_frames": (
                float(values.mean()) if len(values) else nan
            ),
            "std_recovery_frames": (
                float(values.std(ddof=0))
                if len(values) else nan
            ),
            "median_recovery_frames": (
                float(np.median(values))
                if len(values) else nan
            ),
            "min_recovery_frames": (
                float(values.min()) if len(values) else nan
            ),
            "max_recovery_frames": (
                float(values.max()) if len(values) else nan
            ),
            "target_successes": successes,
            "target_failures": failures,
            "target_unknown": unknown,
            "target_success_rate": safe_fraction(
                successes, known
            ),
            "target_coverage": safe_fraction(
                known, total
            ),
        })

        rows.append(row)

    return pd.DataFrame(
        rows,
        columns=RECOVERY_SUMMARY_COLUMNS,
    )
