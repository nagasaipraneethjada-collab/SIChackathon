
import numpy as np

from scipy.io import loadmat


def load_fixation_coordinates(mat_path):
    """
    Load SALICON fixation coordinates.

    Returns:
        coordinates: Zero-based (x, y) coordinates.
        resolution: Original (height, width).
    """

    data = loadmat(
        mat_path,
        squeeze_me=True,
        struct_as_record=False
    )

    resolution = np.asarray(
        data["resolution"]
    ).reshape(-1)

    height = int(resolution[0])
    width = int(resolution[1])

    if "gaze" not in data:

        raise ValueError(
            f"No gaze annotations found: {mat_path}"
        )

    gaze = np.atleast_1d(
        data["gaze"]
    ).flatten()

    all_points = []

    for participant in gaze:

        points = np.asarray(
            getattr(participant, "fixations", []),
            dtype=np.float64
        )

        if points.size == 0:
            continue

        if points.ndim == 1 and points.size == 2:

            points = points.reshape(1, 2)

        if points.ndim != 2 or points.shape[1] != 2:

            raise ValueError(
                f"Invalid fixation shape: {points.shape}"
            )

        all_points.append(points)

    if not all_points:

        raise ValueError(
            f"No fixation points found: {mat_path}"
        )

    coordinates = np.concatenate(
        all_points,
        axis=0
    )

    # Validate numerical values
    if not np.isfinite(coordinates).all():

        raise ValueError("Nonfinite fixation coordinates.")

    if not np.equal(
        coordinates,
        np.round(coordinates)
    ).all():

        raise ValueError("Fractional fixation coordinates.")

    # Convert one-based coordinates to zero-based
    coordinates = coordinates.astype(np.int64) - 1

    x = coordinates[:, 0]
    y = coordinates[:, 1]

    # Validate coordinate boundaries
    valid = (
        (x >= 0)
        & (x < width)
        & (y >= 0)
        & (y < height)
    )

    if not valid.all():

        raise ValueError(
            f"Out-of-bounds fixations: {(~valid).sum()}"
        )

    return coordinates, (height, width)


def create_fixation_map(coordinates, resolution):
    """
    Convert coordinates into a binary fixation map.

    Duplicate locations are represented by one pixel.
    """

    height, width = resolution

    fixation_map = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    x = coordinates[:, 0]
    y = coordinates[:, 1]

    fixation_map[y, x] = 1

    return fixation_map


def load_fixation_map(mat_path):

    coordinates, resolution = (
        load_fixation_coordinates(mat_path)
    )

    fixation_map = create_fixation_map(
        coordinates,
        resolution
    )

    return fixation_map
