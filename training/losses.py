
import torch
import torch.nn as nn
import torch.nn.functional as F


EPS = 1e-8


def normalize_distribution(x, eps=EPS):

    x = x.flatten(start_dim=1)

    x = x.clamp_min(eps)

    x = x / x.sum(dim=1, keepdim=True)

    return x


def kl_divergence_loss(prediction, target):

    pred_dist = normalize_distribution(prediction)

    target_dist = normalize_distribution(target)

    kl = target_dist * (
        torch.log(target_dist)
        - torch.log(pred_dist)
    )

    return kl.sum(dim=1).mean()


def correlation_coefficient(prediction, target, eps=EPS):

    prediction = prediction.flatten(start_dim=1)

    target = target.flatten(start_dim=1)

    pred_centered = prediction - prediction.mean(
        dim=1, keepdim=True
    )

    target_centered = target - target.mean(
        dim=1, keepdim=True
    )

    numerator = (
        pred_centered * target_centered
    ).mean(dim=1)

    pred_variance = pred_centered.square().mean(dim=1)

    target_variance = target_centered.square().mean(dim=1)

    denominator = torch.sqrt(
        (pred_variance + eps)
        * (target_variance + eps)
    )

    cc = numerator / denominator

    return cc.clamp(-1.0, 1.0).mean()


def cc_loss(prediction, target):

    return 1.0 - correlation_coefficient(
        prediction, target
    )


def mse_loss(prediction, target):

    return F.mse_loss(prediction, target)


class SaliencyLoss(nn.Module):

    def __init__(
        self,
        kl_weight=1.0,
        cc_weight=1.0,
        mse_weight=0.5
    ):

        super().__init__()

        self.kl_weight = kl_weight
        self.cc_weight = cc_weight
        self.mse_weight = mse_weight

    def forward(self, prediction, target):

        if prediction.shape != target.shape:

            raise ValueError(
                "Prediction and target shapes must match."
            )

        kl = kl_divergence_loss(
            prediction, target
        )

        cc = cc_loss(
            prediction, target
        )

        mse = mse_loss(
            prediction, target
        )

        total = (
            self.kl_weight * kl
            + self.cc_weight * cc
            + self.mse_weight * mse
        )

        components = {
            "total": total.detach(),
            "kl": kl.detach(),
            "cc_loss": cc.detach(),
            "cc_score": (1.0 - cc).detach(),
            "mse": mse.detach()
        }

        return total, components
