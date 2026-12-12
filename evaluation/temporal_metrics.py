import torch
from motion.optical_flow import warp


def mc_temporal_error(pred_t, pred_prev, flow_t, reset_t=None):
    """Motion-compensated temporal error (lower = less flicker).

    pred_t, pred_prev : (B, 1, H, W) saliency maps at t and t-1
    flow_t            : (B, 2, H, W) flow current->previous
    reset_t           : (B,) bool, True where frame t starts a new scene (skipped)
    Returns a scalar: mean |pred_t - warp(pred_prev)| over valid samples.
    """
    warped = warp(pred_prev, flow_t)
    err = (pred_t - warped).abs().mean(dim=(1, 2, 3))      # (B,)
    if reset_t is not None:
        valid = (~reset_t).to(err.dtype)
        return (err * valid).sum() / valid.sum().clamp(min=1)
    return err.mean()
