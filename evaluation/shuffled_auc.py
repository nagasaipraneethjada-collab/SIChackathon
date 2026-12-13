
import numpy as np

from sklearn.metrics import roc_auc_score

from evaluation.fixation_metrics import prepare_maps


class ShuffledFixationPool:

    def __init__(self, resolution=(480, 640)):

        self.resolution = resolution

        self.coordinates = {}

    def add_image(self, image_id, coordinates):

        coordinates = np.asarray(
            coordinates, dtype=np.int64
        )

        if (
            coordinates.ndim != 2
            or coordinates.shape[1] != 2
        ):

            raise ValueError(
                "Expected coordinates with shape [N, 2]."
            )

        height, width = self.resolution

        x = coordinates[:, 0]
        y = coordinates[:, 1]

        valid = (
            (x >= 0)
            & (x < width)
            & (y >= 0)
            & (y < height)
        )

        if not valid.all():

            raise ValueError(
                "Invalid fixation coordinates."
            )

        if len(coordinates) == 0:

            raise ValueError(
                "Empty fixation coordinates."
            )

        self.coordinates[image_id] = np.unique(
            coordinates,
            axis=0
        )

    def get_negative_coordinates(self, image_id):

        other_coordinates = [

            coordinates

            for other_id, coordinates
            in self.coordinates.items()

            if other_id != image_id
        ]

        if not other_coordinates:

            raise ValueError(
                "No other images available."
            )

        return np.concatenate(
            other_coordinates,
            axis=0
        )

    def __len__(self):

        return len(self.coordinates)


def shuffled_auc_metric(
    prediction,
    fixation_map,
    negative_coordinates,
    repetitions=10,
    seed=42
):

    prediction, fixation_map = prepare_maps(
        prediction,
        fixation_map
    )

    if repetitions < 1:

        raise ValueError(
            "Repetitions must be positive."
        )

    negative_coordinates = np.asarray(
        negative_coordinates,
        dtype=np.int64
    )

    if (
        negative_coordinates.ndim != 2
        or negative_coordinates.shape[1] != 2
    ):

        raise ValueError(
            "Expected negative coordinates [N, 2]."
        )

    height, width = prediction.shape

    x = negative_coordinates[:, 0]
    y = negative_coordinates[:, 1]

    valid = (
        (x >= 0)
        & (x < width)
        & (y >= 0)
        & (y < height)
    )

    if not valid.all():

        raise ValueError(
            "Invalid negative coordinates."
        )

    # Exclude current image's positive pixels

    keep = ~fixation_map[y, x]

    x = x[keep]
    y = y[keep]

    if len(x) == 0:

        raise ValueError(
            "No valid negative fixation locations."
        )

    positive_scores = prediction[fixation_map]

    negative_scores = prediction[y, x]

    n_positive = len(positive_scores)

    rng = np.random.default_rng(seed)

    labels = np.concatenate(
        (
            np.ones(n_positive),
            np.zeros(n_positive)
        )
    )

    auc_scores = []

    for _ in range(repetitions):

        sampled_negatives = rng.choice(
            negative_scores,
            size=n_positive,
            replace=(
                len(negative_scores) < n_positive
            )
        )

        scores = np.concatenate(
            (
                positive_scores,
                sampled_negatives
            )
        )

        auc = roc_auc_score(
            labels,
            scores
        )

        auc_scores.append(auc)

    return float(np.mean(auc_scores))
