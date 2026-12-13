
import numpy as np

from sklearn.metrics import roc_auc_score


class EfficientFixationPool:

    def __init__(self, resolution=(480, 640)):

        self.resolution = resolution

        self.image_points = {}

        self.image_ranges = {}

        self.pool = None

    def add_image(self, image_id, coordinates):

        if self.pool is not None:

            raise RuntimeError(
                "Cannot add images after finalizing."
            )

        if image_id in self.image_points:

            raise ValueError(
                f"Duplicate image ID: {image_id}"
            )

        height, width = self.resolution

        coordinates = np.asarray(
            coordinates,
            dtype=np.int64
        )

        if (
            coordinates.ndim != 2
            or coordinates.shape[1] != 2
        ):

            raise ValueError(
                "Expected coordinates [N, 2]."
            )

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

        indices = np.unique(
            y * width + x
        ).astype(np.int32)

        if len(indices) == 0:

            raise ValueError("Empty fixation points.")

        self.image_points[image_id] = indices

    def finalize(self):

        if len(self.image_points) < 2:

            raise ValueError(
                "At least two images are required."
            )

        arrays = []

        offset = 0

        for image_id, indices in (
            self.image_points.items()
        ):

            start = offset

            end = start + len(indices)

            self.image_ranges[image_id] = (
                start, end
            )

            arrays.append(indices)

            offset = end

        self.pool = np.concatenate(arrays)

        return self

    def get_positive_indices(self, image_id):

        return self.image_points[image_id]

    def sample_negatives(
        self,
        image_id,
        count,
        rng
    ):

        if self.pool is None:

            raise RuntimeError(
                "Finalize the pool first."
            )

        start, end = self.image_ranges[image_id]

        positive_indices = (
            self.get_positive_indices(image_id)
        )

        available = len(self.pool) - (end - start)

        if available <= 0:

            raise ValueError(
                "No other image fixations."
            )

        selected = []

        selected_positions = set()

        remaining = count

        attempts = 0

        while remaining > 0:

            attempts += 1

            if attempts > 100:

                raise RuntimeError(
                    "Insufficient negative candidates."
                )

            positions = rng.integers(
                0,
                available,
                size=max(remaining * 2, 32)
            )

            # Skip the current image's range.

            positions = positions + (
                positions >= start
            ) * (end - start)

            candidates = self.pool[positions]

            valid = ~np.isin(
                candidates,
                positive_indices
            )

            for position, pixel in zip(
                positions[valid],
                candidates[valid]
            ):

                position = int(position)

                if position in selected_positions:

                    continue

                selected_positions.add(position)

                selected.append(pixel)

                remaining -= 1

                if remaining == 0:

                    break

        return np.asarray(
            selected,
            dtype=np.int32
        )

    def __len__(self):

        return len(self.image_points)


def efficient_shuffled_auc(
    prediction,
    image_id,
    pool,
    repetitions=10,
    seed=42
):

    prediction = np.asarray(
        prediction,
        dtype=np.float64
    )

    if prediction.shape != pool.resolution:

        raise ValueError(
            "Prediction resolution mismatch."
        )

    if not np.isfinite(prediction).all():

        raise ValueError(
            "Invalid prediction values."
        )

    if repetitions < 1:

        raise ValueError(
            "Repetitions must be positive."
        )

    flat = prediction.reshape(-1)

    positives = pool.get_positive_indices(
        image_id
    )

    positive_scores = flat[positives]

    count = len(positives)

    rng = np.random.default_rng(seed)

    labels = np.concatenate([
        np.ones(count),
        np.zeros(count)
    ])

    auc_scores = []

    for _ in range(repetitions):

        negatives = pool.sample_negatives(
            image_id,
            count,
            rng
        )

        negative_scores = flat[negatives]

        scores = np.concatenate([
            positive_scores,
            negative_scores
        ])

        auc_scores.append(
            roc_auc_score(labels, scores)
        )

    return float(np.mean(auc_scores))
