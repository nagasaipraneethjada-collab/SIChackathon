
import torch


EPS = 1e-8


def normalize_distribution(x, eps=EPS):

    x = x.flatten(start_dim=1).float()

    x = x.clamp_min(eps)

    return x / x.sum(dim=1, keepdim=True)


def cc_metric(prediction, target, eps=EPS):

    prediction = prediction.flatten(1).float()

    target = target.flatten(1).float()

    prediction = prediction - prediction.mean(
        dim=1, keepdim=True
    )

    target = target - target.mean(
        dim=1, keepdim=True
    )

    numerator = (prediction * target).sum(dim=1)

    denominator = (
        torch.linalg.vector_norm(prediction, dim=1)
        * torch.linalg.vector_norm(target, dim=1)
    )

    cc = numerator / denominator.clamp_min(eps)

    return cc.clamp(-1.0, 1.0)


def sim_metric(prediction, target):

    prediction = normalize_distribution(prediction)

    target = normalize_distribution(target)

    similarity = torch.minimum(
        prediction, target
    ).sum(dim=1)

    return similarity.clamp(0.0, 1.0)


def kl_metric(prediction, target):

    prediction = normalize_distribution(prediction)

    target = normalize_distribution(target)

    kl = target * (
        torch.log(target)
        - torch.log(prediction)
    )

    return kl.sum(dim=1).clamp_min(0.0)


def mse_metric(prediction, target):

    prediction = prediction.flatten(1).float()

    target = target.flatten(1).float()

    return (
        prediction - target
    ).square().mean(dim=1)


@torch.no_grad()
def compute_saliency_metrics(
    prediction,
    target,
    reduction="mean"
):

    if prediction.shape != target.shape:

        raise ValueError(
            "Prediction and target shapes must match."
        )

    if prediction.ndim != 4:

        raise ValueError(
            "Expected tensors with shape [B, C, H, W]."
        )

    if reduction not in ["mean", "none"]:

        raise ValueError(
            "Reduction must be 'mean' or 'none'."
        )

    metrics = {

        "cc": cc_metric(prediction, target),

        "sim": sim_metric(prediction, target),

        "kl": kl_metric(prediction, target),

        "mse": mse_metric(prediction, target)
    }

    if reduction == "mean":

        metrics = {
            name: value.mean()
            for name, value in metrics.items()
        }

    return metrics
