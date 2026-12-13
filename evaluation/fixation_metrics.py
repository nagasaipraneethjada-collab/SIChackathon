from sklearn.metrics import roc_auc_score
import numpy as np
import torch
import torch.nn.functional as F


EPS = 1e-8


def prepare_maps(prediction, fixation_map):
    """
    Validate prediction and binary fixation maps.
    """

    prediction = np.asarray(
        prediction, dtype=np.float64
    )

    fixation_map = np.asarray(fixation_map)

    if prediction.ndim != 2:

        raise ValueError(
            "Prediction must be a 2D saliency map."
        )

    if prediction.shape != fixation_map.shape:

        raise ValueError(
            "Prediction and fixation shapes must match."
        )

    if not np.isfinite(prediction).all():

        raise ValueError(
            "Prediction contains nonfinite values."
        )

    if not np.isin(fixation_map, [0, 1]).all():

        raise ValueError(
            "Fixation map must be binary."
        )

    fixation_map = fixation_map.astype(bool)

    if not fixation_map.any():

        raise ValueError("No fixation pixels found.")

    return prediction, fixation_map


def nss_metric(prediction, fixation_map):
    """
    Normalized Scanpath Saliency.
    """

    prediction, fixation_map = prepare_maps(
        prediction, fixation_map
    )

    mean = prediction.mean()

    std = prediction.std()

    if std < EPS:
        return 0.0

    normalized = (
        prediction - mean
    ) / std

    nss = normalized[fixation_map].mean()

    return float(nss)



def auc_judd_metric(prediction, fixation_map):
    """
    Fixation versus non-fixation ROC-AUC.

    Uses all score thresholds and deterministic
    handling of tied prediction values.
    """

    prediction, fixation_map = prepare_maps(
        prediction, fixation_map
    )

    if fixation_map.all():

        raise ValueError(
            "No non-fixation pixels available."
        )

    labels = fixation_map.flatten().astype(
        np.uint8
    )

    scores = prediction.flatten()

    auc = roc_auc_score(labels, scores)

    return float(auc)

def resize_prediction(
    prediction,
    output_size=(480, 640)
):
    """
    Resize model predictions to original resolution.

    Input: [B, 1, H, W]
    """

    if prediction.ndim != 4:

        raise ValueError(
            "Expected [B, 1, H, W] tensor."
        )

    if prediction.shape[1] != 1:

        raise ValueError(
            "Expected single-channel saliency maps."
        )

    resized = F.interpolate(
        prediction,
        size=output_size,
        mode="bilinear",
        align_corners=False
    )

    return resized


def compute_fixation_metrics(
    prediction,
    fixation_map
):

    return {

        "nss": nss_metric(
            prediction,
            fixation_map
        ),

        "auc_judd": auc_judd_metric(
            prediction,
            fixation_map
        )
    }
