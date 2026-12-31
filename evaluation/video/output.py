
"""Persist common video saliency evaluation results."""

import hashlib
import json
import platform
import re
import shutil
import subprocess
import tempfile

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

from evaluation.video.config import (
    resolve_project_path,
    validate_config,
)

from evaluation.video.runner import EvaluationRun

from evaluation.video.runner_contracts import (
    RunnerSettings,
)

from evaluation.video.records import (
    UNIFIED_FRAME_RECORD_COLUMNS,
)

from evaluation.video.transition_records import (
    TRANSITION_RECORD_COLUMNS,
)


OUTPUT_SCHEMA_VERSION = "1.1"


def create_run_id():

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    return f"run_{timestamp}_{uuid4().hex[:8]}"


def validate_run_id(run_id):

    if (
        not isinstance(run_id, str)
        or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}",
            run_id,
        )
    ):

        raise ValueError("Invalid run identifier.")

    return run_id


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def git_metadata():

    root = resolve_project_path(".")

    try:

        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()

        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()

        return {
            "commit": commit,
            "working_tree_dirty": bool(status),
        }

    except (
        OSError,
        subprocess.SubprocessError,
    ):

        return {
            "commit": None,
            "working_tree_dirty": None,
        }


def environment_metadata():

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "opencv": cv2.__version__,
        "pyyaml": yaml.__version__,
    }


def validate_output_settings(output):

    required = (
        "save_per_frame",
        "save_per_transition",
        "save_per_video",
        "save_summary",
        "save_metadata",
        "save_dense_predictions",
        "overwrite_existing",
    )

    for name in required:

        if type(output.get(name)) is not bool:

            raise ValueError(
                f"Output setting {name} must be boolean."
            )

    if output["save_dense_predictions"]:

        raise NotImplementedError(
            "Dense prediction persistence is unsupported."
        )


def build_output_tables(run, output):

    tables = {}

    if output["save_per_frame"]:

        tables["per_frame.csv"] = pd.DataFrame(
            run.evaluation.frame_records,
            columns=UNIFIED_FRAME_RECORD_COLUMNS,
        )

    if output["save_per_transition"]:

        tables["per_transition.csv"] = pd.DataFrame(
            run.evaluation.transition_records,
            columns=TRANSITION_RECORD_COLUMNS,
        )

    for name, table in (
        run.aggregation.tables(copy=False).items()
    ):

        if name.endswith("_per_video"):

            enabled = output["save_per_video"]

        else:

            enabled = output["save_summary"]

        if enabled:

            tables[f"{name}.csv"] = table

    return tables


def build_run_metadata(run, run_id, manifest):

    return {
        "output_schema_version": (
            OUTPUT_SCHEMA_VERSION
        ),

        "run_id": run_id,

        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "runtime": run.runtime_metadata,

        "progress": (
            run.evaluation.progress.metadata()
        ),

        "models": (
            run.evaluation.model_metadata
        ),

        "motion": (
            run.evaluation.motion_metadata
        ),

        "fixation_pool": (
            run.evaluation.fixation_pool_metadata
        ),

        "aggregation": (
            run.aggregation.metadata()
        ),

        "environment": environment_metadata(),

        "git": git_metadata(),

        "files": manifest,
    }


def save_evaluation_run(
    run,
    config,
    run_id=None,
    *,
    output_root=None,
):
    """Save a validated evaluation run to a new directory.

    Files are staged in a temporary directory before
    publishing the completed output directory.
    """

    if not isinstance(run, EvaluationRun):

        raise TypeError(
            "run must be an EvaluationRun."
        )

    run.validate()

    validate_config(
        config,
        check_weights=False,
    )

    if (
        RunnerSettings.from_config(config)
        != run.evaluation.settings
    ):

        raise ValueError(
            "Configuration does not match evaluated settings."
        )

    output = config["output"]

    validate_output_settings(output)

    run_id = validate_run_id(
        create_run_id() if run_id is None else run_id
    )

    root = resolve_project_path(
        output["directory"]
        if output_root is None
        else output_root
    )

    root = Path(root)

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = root / run_id

    if destination.is_symlink():

        raise ValueError(
            "Output destination cannot be a symlink."
        )

    if destination.exists():

        if not output["overwrite_existing"]:

            raise FileExistsError(
                f"Output already exists: {destination}"
            )

        if not destination.is_dir():

            raise ValueError(
                "Output destination must be a directory."
            )

    tables = build_output_tables(
        run,
        output,
    )

    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{run_id}_",
            dir=root,
        )
    )

    backup = None

    try:

        manifest = {}

        for filename, table in tables.items():

            path = staging / filename

            table.to_csv(
                path,
                index=False,
                encoding="utf-8",
            )

            manifest[filename] = {
                "rows": len(table),
                "columns": len(table.columns),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }

        if output["save_metadata"]:

            config_path = (
                staging / "config_snapshot.yaml"
            )

            with config_path.open(
                "w",
                encoding="utf-8",
            ) as handle:

                yaml.safe_dump(
                    config,
                    handle,
                    sort_keys=False,
                )

            manifest[config_path.name] = {
                "bytes": config_path.stat().st_size,
                "sha256": sha256_file(config_path),
            }

            metadata = build_run_metadata(
                run,
                run_id,
                manifest,
            )

            with (
                staging / "run_metadata.json"
            ).open(
                "w",
                encoding="utf-8",
            ) as handle:

                json.dump(
                    metadata,
                    handle,
                    indent=2,
                    allow_nan=False,
                )

                handle.write("\n")

        if destination.exists():

            if not output["overwrite_existing"]:

                raise FileExistsError(
                    f"Output already exists: {destination}"
                )

            backup = root / (
                f".{run_id}_backup_{uuid4().hex}"
            )

            destination.rename(backup)

        try:

            staging.rename(destination)

        except Exception:

            if (
                backup is not None
                and backup.exists()
                and not destination.exists()
            ):

                backup.rename(destination)

            raise

        if backup is not None:

            shutil.rmtree(backup)

    finally:

        if staging.exists():

            shutil.rmtree(staging)

    return destination
