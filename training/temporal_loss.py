import torch
from motion.optical_flow import warp
from evaluation.temporal_metrics import mc_temporal_error


def temporal_consistency_loss(pred_t, pred_prev, flow_t, reset_t=None,
                              frame_t=None, frame_prev=None, alpha=50.0):
    """Training loss: the current saliency map should match the flow-warped previous one.

    Optional frame_t / frame_prev (B, 3, H, W, same size as the maps): used to
    down-weight occluded pixels, where warping is wrong (weight = exp(-alpha * diff^2)).
    reset_t (B,) bool: scene cuts are excluded.
    """
    if frame_t is not None and frame_prev is not None:
        diff = (frame_t - warp(frame_prev, flow_t)).pow(2).mean(dim=1, keepdim=True)
        mask = torch.exp(-alpha * diff)
        warped = warp(pred_prev, flow_t)
        err = (mask * (pred_t - warped).abs()).mean(dim=(1, 2, 3))
        if reset_t is not None:
            valid = (~reset_t).to(err.dtype)
            return (err * valid).sum() / valid.sum().clamp(min=1)
        return err.mean()
    return mc_temporal_error(pred_t, pred_prev, flow_t, reset_t)
