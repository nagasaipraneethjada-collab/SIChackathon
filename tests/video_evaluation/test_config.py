import unittest
from copy import deepcopy

from evaluation.video.config import (
    load_config,
    validate_config,
    get_video_ids,
    get_device,
    get_enabled_models,
    resolve_project_path
)


class TestVideoEvaluationConfig(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.original = load_config()

    def setUp(self):
        self.config = deepcopy(self.original)

    def test_valid_configuration(self):
        self.assertIs(
            validate_config(self.config),
            self.config
        )

    def test_pilot_validation_ids(self):
        self.assertEqual(
            get_video_ids(self.config),
            list(range(41, 51))
        )

    def test_official_splits(self):

        train = set(
            get_video_ids(
                self.config, "official_train"
            )
        )

        val = set(
            get_video_ids(
                self.config, "official_validation"
            )
        )

        test = set(
            get_video_ids(
                self.config, "official_test"
            )
        )

        self.assertEqual(len(train), 600)
        self.assertEqual(len(val), 100)
        self.assertEqual(len(test), 300)

        self.assertTrue(train.isdisjoint(val))
        self.assertTrue(train.isdisjoint(test))
        self.assertTrue(val.isdisjoint(test))

        self.assertEqual(
            train | val | test,
            set(range(1, 1001))
        )

    def test_device_selection(self):
        self.assertIn(
            get_device(self.config).type,
            ["cpu", "cuda", "mps"]
        )

    def test_enabled_model_weights(self):

        models = get_enabled_models(self.config)

        self.assertGreater(len(models), 0)

        for name, model in models.items():

            with self.subTest(model=name):

                path = resolve_project_path(
                    model["weights"]
                )

                self.assertTrue(path.is_file())

    def test_overlapping_splits(self):

        self.config["dataset"]["splits"][
            "pilot_validation"
        ]["first_video"] = 40

        with self.assertRaises(ValueError):
            validate_config(self.config)

    def test_invalid_stride(self):

        self.config["dataset"]["frame_stride"] = 4

        with self.assertRaises(ValueError):
            validate_config(self.config)

    def test_invalid_resolution(self):

        self.config["preprocessing"][
            "image_height"
        ] = 224

        with self.assertRaises(ValueError):
            validate_config(self.config)

    def test_invalid_color_format(self):

        self.config["preprocessing"][
            "color_format"
        ] = "BGR"

        with self.assertRaises(ValueError):
            validate_config(self.config)

    def test_invalid_normalization(self):

        self.config["preprocessing"][
            "normalization"
        ]["std"][0] = 0

        with self.assertRaises(ValueError):
            validate_config(self.config)

    def test_no_enabled_models(self):

        for model in self.config["models"].values():
            model["enabled"] = False

        with self.assertRaises(ValueError):
            validate_config(self.config)

    def test_missing_weights(self):

        self.config["models"]["spatial_salicon"][
            "weights"
        ] = "missing.pth"

        with self.assertRaises(ValueError):
            validate_config(self.config)

    def test_missing_fixation_path(self):

        self.config["metrics"]["fixation"][
            "enabled"
        ] = True

        self.config["dataset"]["paths"][
            "fixation_maps"
        ] = None

        with self.assertRaises(ValueError):
            validate_config(self.config)

    def test_invalid_device(self):

        self.config["inference"][
            "device"
        ] = "invalid"

        with self.assertRaises(ValueError):
            validate_config(self.config)

    def test_disabled_continuous_inference(self):

        self.config["inference"][
            "continuous_video"
        ] = False

        with self.assertRaises(ValueError):
            validate_config(self.config)


if __name__ == "__main__":
    unittest.main()
