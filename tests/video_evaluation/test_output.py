
"""Permanent tests for evaluation output persistence."""

import json
import tempfile
import unittest

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

import test_runner

from evaluation.video.output import (
    create_run_id,
    validate_run_id,
    save_evaluation_run,
    sha256_file,
)

from evaluation.video.records import (
    UNIFIED_FRAME_RECORD_COLUMNS,
)

from evaluation.video.transition_records import (
    TRANSITION_RECORD_COLUMNS,
)

from evaluation.video.aggregation_integration import (
    AGGREGATION_TABLE_SCHEMAS,
    TEMPORAL_TABLE_NAMES,
)


class TestOutputPersistence(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        fixture = test_runner.TestEvaluationRunner()
        fixture.setUp()

        cls.config = fixture.config
        cls.run_result = fixture.execute_runner()

    def setUp(self):

        self.config = deepcopy(
            type(self).config
        )

        self.temp = tempfile.TemporaryDirectory()

        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)

    def save(self, run_id="test_run", run=None):

        return save_evaluation_run(
            self.run_result if run is None else run,
            self.config,
            run_id=run_id,
            output_root=self.root,
        )

    def test_generated_run_ids(self):

        identifiers = {
            create_run_id()
            for _ in range(100)
        }

        self.assertEqual(len(identifiers), 100)

        for identifier in identifiers:

            self.assertEqual(
                validate_run_id(identifier),
                identifier,
            )

    def test_invalid_run_ids(self):

        for identifier in (
            "",
            ".",
            "..",
            "../escape",
            "nested/path",
            "/absolute",
            "invalid name",
            "a" * 129,
            123,
            None,
        ):

            with self.subTest(identifier=identifier):

                with self.assertRaises(ValueError):

                    validate_run_id(identifier)

    def test_all_output_files(self):

        destination = self.save()

        expected = {
            "per_frame.csv",
            "per_transition.csv",
            "run_metadata.json",
            "config_snapshot.yaml",
        }

        expected.update(
            f"{name}.csv"
            for name in AGGREGATION_TABLE_SCHEMAS
        )

        self.assertEqual(
            {path.name for path in destination.iterdir()},
            expected,
        )

    def test_csv_schemas(self):

        destination = self.save()

        schemas = {
            "per_frame": UNIFIED_FRAME_RECORD_COLUMNS,
            "per_transition": TRANSITION_RECORD_COLUMNS,
            **AGGREGATION_TABLE_SCHEMAS,
        }

        for name, columns in schemas.items():

            with self.subTest(table=name):

                table = pd.read_csv(
                    destination / f"{name}.csv"
                )

                self.assertEqual(
                    list(table.columns),
                    list(columns),
                )

    def test_manifest_checksums(self):

        destination = self.save()

        metadata = json.loads(
            (
                destination / "run_metadata.json"
            ).read_text()
        )

        self.assertEqual(
            len(metadata["files"]), 14
        )

        for filename, info in (
            metadata["files"].items()
        ):

            path = destination / filename

            self.assertEqual(
                sha256_file(path),
                info["sha256"],
            )

            self.assertEqual(
                path.stat().st_size,
                info["bytes"],
            )

    def test_config_snapshot(self):

        destination = self.save()

        snapshot = yaml.safe_load(
            (
                destination / "config_snapshot.yaml"
            ).read_text()
        )

        self.assertEqual(snapshot, self.config)

    def test_overwrite_protection(self):

        destination = self.save()

        metadata_path = (
            destination / "run_metadata.json"
        )

        original = metadata_path.read_bytes()

        with self.assertRaises(FileExistsError):

            self.save()

        self.assertEqual(
            metadata_path.read_bytes(),
            original,
        )

    def test_explicit_overwrite(self):

        destination = self.save()

        marker = destination / "old_file.txt"

        marker.write_text("old output")

        self.config["output"][
            "overwrite_existing"
        ] = True

        updated = self.save()

        self.assertEqual(updated, destination)

        self.assertFalse(marker.exists())

        self.assertEqual(
            len(list(updated.iterdir())), 15
        )

        self.assertEqual(
            len(list(self.root.iterdir())), 1
        )

    def test_selective_output(self):

        self.config["output"][
            "save_per_frame"
        ] = False

        self.config["output"][
            "save_per_transition"
        ] = False

        self.config["output"][
            "save_per_video"
        ] = False

        destination = self.save()

        expected = {
            f"{name}.csv"
            for name in AGGREGATION_TABLE_SCHEMAS
            if not name.endswith("_per_video")
        }

        expected.update({
            "run_metadata.json",
            "config_snapshot.yaml",
        })

        self.assertEqual(
            {path.name for path in destination.iterdir()},
            expected,
        )

    def test_metadata_disabled(self):

        self.config["output"][
            "save_metadata"
        ] = False

        destination = self.save()

        self.assertFalse(
            (destination / "run_metadata.json").exists()
        )

        self.assertFalse(
            (destination / "config_snapshot.yaml").exists()
        )

        self.assertEqual(
            len(list(destination.iterdir())), 13
        )

    def test_summary_disabled(self):

        self.config["output"][
            "save_summary"
        ] = False

        destination = self.save()

        self.assertEqual(
            {path.name for path in destination.iterdir()},
            {
                "per_frame.csv",
                "per_transition.csv",
                "frame_per_video.csv",
                "temporal_per_video.csv",
                "run_metadata.json",
                "config_snapshot.yaml",
            },
        )

    def test_empty_temporal_csv_schemas(self):

        fixture = test_runner.TestEvaluationRunner()
        fixture.setUp()

        fixture.config["metrics"]["temporal"][
            "enabled"
        ] = False

        run = fixture.execute_runner()

        self.config = fixture.config

        destination = self.save(run=run)

        transitions = pd.read_csv(
            destination / "per_transition.csv"
        )

        self.assertTrue(transitions.empty)

        self.assertEqual(
            list(transitions.columns),
            list(TRANSITION_RECORD_COLUMNS),
        )

        for name in TEMPORAL_TABLE_NAMES:

            table = pd.read_csv(
                destination / f"{name}.csv"
            )

            self.assertTrue(table.empty)

            self.assertEqual(
                list(table.columns),
                list(AGGREGATION_TABLE_SCHEMAS[name]),
            )

    def test_configuration_mismatch(self):

        self.config["dataset"][
            "max_videos"
        ] = 1

        with self.assertRaises(ValueError):

            self.save()

        self.assertEqual(
            list(self.root.iterdir()), []
        )

    def test_dense_predictions_rejected(self):

        self.config["output"][
            "save_dense_predictions"
        ] = True

        with self.assertRaises(
            (NotImplementedError, ValueError)
        ):

            self.save()

    def test_failed_write_cleanup(self):

        with patch.object(
            pd.DataFrame,
            "to_csv",
            side_effect=OSError("Simulated write failure"),
        ):

            with self.assertRaises(OSError):

                self.save()

        self.assertEqual(
            list(self.root.iterdir()), []
        )

    def test_failed_overwrite_preserves_results(self):

        destination = self.save()

        original = {
            path.name: path.read_bytes()
            for path in destination.iterdir()
        }

        self.config["output"][
            "overwrite_existing"
        ] = True

        with patch.object(
            pd.DataFrame,
            "to_csv",
            side_effect=OSError("Simulated write failure"),
        ):

            with self.assertRaises(OSError):

                self.save()

        current = {
            path.name: path.read_bytes()
            for path in destination.iterdir()
        }

        self.assertEqual(current, original)

        self.assertEqual(
            len(list(self.root.iterdir())), 1
        )


if __name__ == "__main__":

    unittest.main()
