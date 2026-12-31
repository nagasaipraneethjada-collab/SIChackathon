"""Regression tests for sequential DHF1K evaluation loading."""

import tempfile
import unittest
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch

import cv2
import numpy as np
import torch

from evaluation.video.config import load_config
from evaluation.video.dhf1k_loader import (
    DHF1KSequentialLoader,
)


class TestDHF1KSequentialLoader(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(
            prefix="dhf1k_regression_"
        )
        cls.addClassCleanup(cls.temp.cleanup)

        cls.root = Path(cls.temp.name)

        cls.create_video(41, 6)
        cls.create_video(42, 4)

        cls.config = load_config()

        cls.config["dataset"]["root"] = str(cls.root)
        cls.config["dataset"]["max_videos"] = 2

        cls.config["dataset"]["paths"][
            "fixation_maps"
        ] = "fixation"

        cls.config["metrics"]["fixation"][
            "enabled"
        ] = True

        cls.frames = list(
            DHF1KSequentialLoader(cls.config)
        )

    @classmethod
    def create_video(cls, video_id, count):
        video_dir = cls.root / "video"
        video_dir.mkdir(parents=True, exist_ok=True)

        annotation = (
            cls.root / "annotation" / f"{video_id:04d}"
        )

        maps = annotation / "maps"
        fixations = annotation / "fixation"

        maps.mkdir(parents=True)
        fixations.mkdir()

        writer = cv2.VideoWriter(
            str(video_dir / f"{video_id:03d}.AVI"),
            cv2.VideoWriter_fourcc(*"MJPG"),
            25.0,
            (320, 240),
        )

        try:
            if not writer.isOpened():
                raise RuntimeError(
                    "Synthetic AVI writer unavailable."
                )

            for index in range(1, count + 1):
                frame = np.zeros(
                    (240, 320, 3), dtype=np.uint8
                )

                frame[:, :, 2] = 180

                x = 10 + index * 20

                cv2.rectangle(
                    frame,
                    (x, 60),
                    (x + 30, 100),
                    (0, 255, 0),
                    -1,
                )

                writer.write(frame)

                saliency = np.full(
                    (120, 160),
                    index * 20,
                    dtype=np.uint8,
                )

                if not (video_id == 41 and index == 2):
                    if not cv2.imwrite(
                        str(maps / f"{index:04d}.png"),
                        saliency,
                    ):
                        raise RuntimeError(
                            "Saliency fixture write failed."
                        )

                fixation = np.zeros(
                    (120, 160), dtype=np.uint8
                )

                if index != 3:
                    fixation[20, index * 10] = 255

                if index != 4:
                    if not cv2.imwrite(
                        str(fixations / f"{index:04d}.png"),
                        fixation,
                    ):
                        raise RuntimeError(
                            "Fixation fixture write failed."
                        )

        finally:
            writer.release()

    def setUp(self):
        self.settings = deepcopy(self.config)

    def test_selected_video_ids(self):
        loader = DHF1KSequentialLoader(self.settings)
        self.assertEqual(loader.video_ids, [41, 42])

    def test_total_frame_count(self):
        self.assertEqual(len(self.frames), 10)

    def test_exact_frame_order(self):
        expected = (
            [(41, i) for i in range(1, 7)]
            + [(42, i) for i in range(1, 5)]
        )

        self.assertEqual(
            [(f.video_id, f.frame_index) for f in self.frames],
            expected,
        )

    def test_rgb_contract(self):
        for frame in self.frames:
            with self.subTest(frame=frame.frame_id):
                self.assertEqual(
                    tuple(frame.rgb.shape), (3, 192, 256)
                )
                self.assertEqual(
                    frame.rgb.dtype, torch.float32
                )
                self.assertTrue(
                    torch.isfinite(frame.rgb).all().item()
                )
                self.assertGreaterEqual(
                    frame.rgb.min().item(), 0
                )
                self.assertLessEqual(
                    frame.rgb.max().item(), 1
                )

    def test_rgb_channel_order(self):
        frame = self.frames[0]

        self.assertGreater(
            frame.rgb[0, 0, 0].item(), 0.6
        )

        self.assertLess(
            frame.rgb[2, 0, 0].item(), 0.1
        )

    def test_missing_saliency_preserved(self):
        self.assertIsNone(self.frames[1].saliency)
        self.assertIsNotNone(self.frames[2].saliency)

    def test_saliency_alignment(self):
        for frame in self.frames:
            if frame.saliency is None:
                continue

            expected = torch.full(
                (1, 192, 256),
                frame.frame_index * 20 / 255.0,
            )

            self.assertTrue(
                torch.allclose(frame.saliency, expected)
            )

    def test_annotation_resolution(self):
        for frame in self.frames:
            self.assertEqual(
                frame.original_size, (120, 160)
            )

    def test_fixation_resolution_and_values(self):
        frame = self.frames[0]

        self.assertEqual(
            frame.fixation_map.shape, (120, 160)
        )

        self.assertEqual(frame.fixation_count, 1)
        self.assertEqual(frame.fixation_map[20, 10], 1)

    def test_empty_fixation_annotation(self):
        frame = self.frames[2]

        self.assertTrue(frame.has_fixation_annotation)
        self.assertFalse(frame.has_fixations)
        self.assertEqual(frame.fixation_count, 0)

    def test_missing_fixation_annotation(self):
        frame = self.frames[3]

        self.assertFalse(frame.has_fixation_annotation)
        self.assertIsNone(frame.fixation_map)
        self.assertIsNone(frame.fixation_count)

    def test_video_boundary_reset(self):
        self.assertEqual(
            [
                f.frame_id
                for f in self.frames
                if f.should_reset
            ],
            ["0041_000001", "0042_000001"],
        )

    def test_scene_detection_is_separate(self):
        self.assertTrue(
            all(not f.is_scene_cut for f in self.frames)
        )

    def test_timestamps(self):
        for frame in self.frames:
            self.assertAlmostEqual(
                frame.timestamp_seconds,
                (frame.frame_index - 1) / 25.0,
                places=8,
            )

    def test_frame_validation(self):
        for frame in self.frames:
            self.assertIs(frame.validate(), frame)

    def test_frame_limit(self):
        self.settings["dataset"][
            "max_frames_per_video"
        ] = 3

        frames = list(
            DHF1KSequentialLoader(self.settings)
        )

        self.assertEqual(len(frames), 6)

        self.assertEqual(
            [f.frame_index for f in frames],
            [1, 2, 3, 1, 2, 3],
        )

    def test_disabled_fixation_loading(self):
        self.settings["metrics"]["fixation"][
            "enabled"
        ] = False

        frames = list(
            DHF1KSequentialLoader(self.settings)
        )

        self.assertTrue(
            all(f.fixation_map is None for f in frames)
        )

    def test_repeatable_decoding(self):
        repeated = list(
            DHF1KSequentialLoader(self.settings)
        )

        self.assertEqual(len(repeated), len(self.frames))

        for first, second in zip(self.frames, repeated):
            self.assertEqual(
                first.frame_id, second.frame_id
            )

            self.assertTrue(
                torch.equal(first.rgb, second.rgb)
            )

    def test_missing_video_rejected(self):
        self.settings["dataset"]["max_videos"] = 3

        with self.assertRaises(FileNotFoundError):
            DHF1KSequentialLoader(self.settings)

    def test_missing_dataset_root_rejected(self):
        self.settings["dataset"]["root"] = str(
            self.root / "nonexistent"
        )

        with self.assertRaises(FileNotFoundError):
            DHF1KSequentialLoader(self.settings)

    def test_unselected_video_rejected(self):
        loader = DHF1KSequentialLoader(self.settings)

        with self.assertRaises(ValueError):
            list(loader.iter_video(43))

    def test_corrupt_annotation_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrupt.png"
            path.write_bytes(b"invalid PNG data")

            with self.assertRaises(ValueError):
                DHF1KSequentialLoader.read_annotation(path)

    def test_nonbinary_fixation_rejected(self):
        fixation = np.full(
            (120, 160), 127, dtype=np.uint8
        )

        with self.assertRaises(ValueError):
            DHF1KSequentialLoader.preprocess_fixation(
                fixation
            )

    def test_mismatched_annotation_dimensions(self):
        rgb = np.zeros(
            (240, 320, 3), dtype=np.uint8
        )

        saliency = np.zeros(
            (120, 160), dtype=np.uint8
        )

        fixation = np.zeros(
            (60, 80), dtype=np.uint8
        )

        with self.assertRaises(ValueError):
            DHF1KSequentialLoader.get_original_size(
                rgb, saliency, fixation
            )

    def test_missing_annotations_resolution_fallback(self):
        rgb = np.zeros(
            (240, 320, 3), dtype=np.uint8
        )

        self.assertEqual(
            DHF1KSequentialLoader.get_original_size(
                rgb, None, None
            ),
            (240, 320),
        )

    def test_decoder_released_after_generator_close(self):
        loader = DHF1KSequentialLoader(self.settings)

        with patch(
            "evaluation.video.dhf1k_loader.cv2.VideoCapture"
        ) as factory:
            capture = factory.return_value
            capture.isOpened.return_value = True
            capture.get.return_value = 25.0

            capture.read.return_value = (
                True,
                np.zeros(
                    (240, 320, 3), dtype=np.uint8
                ),
            )

            stream = loader.iter_video(41)

            try:
                next(stream)
            finally:
                stream.close()

            capture.release.assert_called_once()

    def test_premature_decoding_rejected(self):
        loader = DHF1KSequentialLoader(self.settings)

        with patch(
            "evaluation.video.dhf1k_loader.cv2.VideoCapture"
        ) as factory:
            capture = factory.return_value
            capture.isOpened.return_value = True

            capture.get.side_effect = lambda prop: (
                25.0
                if prop == cv2.CAP_PROP_FPS
                else 6.0
            )

            capture.read.side_effect = [
                (
                    True,
                    np.zeros(
                        (240, 320, 3), dtype=np.uint8
                    ),
                ),
                (False, None),
            ]

            with self.assertRaises(OSError):
                list(loader.iter_video(41))

            capture.release.assert_called_once()

    def test_unreadable_video_rejected(self):
        loader = DHF1KSequentialLoader(self.settings)

        with patch(
            "evaluation.video.dhf1k_loader.cv2.VideoCapture"
        ) as factory:
            capture = factory.return_value
            capture.isOpened.return_value = False

            with self.assertRaises(OSError):
                list(loader.iter_video(41))

            capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
