import torch
from motion.optical_flow import warp, in_bounds_mask


def mc_temporal_error(pred_t, pred_prev, flow_t, reset_t=None,
                      frame_t=None, frame_prev=None, occ_thr=0.1):
    """Motion-compensated temporal error (lower = less flicker).

    pred_t, pred_prev : (B, 1, H, W) saliency maps at t and t-1
    flow_t            : (B, 2, H, W) flow current->previous
    reset_t           : (B,) bool, True where frame t starts a new scene (skipped)
    frame_t, frame_prev (optional, (B,3,H,W) in [0,1], same size as the maps):
        if given, pixels whose warped previous frame doesn't match the current
        frame by more than occ_thr are treated as occluded and left out.
    Pixels whose warp source falls outside the image are always left out.
    """
    warped = warp(pred_prev, flow_t)
    mask = in_bounds_mask(flow_t)
    if frame_t is not None and frame_prev is not None:
        photo = (frame_t - warp(frame_prev, flow_t)).abs().mean(dim=1, keepdim=True)
        mask = mask * (photo < occ_thr).to(mask.dtype)
    err_map = (pred_t - warped).abs() * mask
    err = err_map.sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3)).clamp(min=1)    # (B,)
    if reset_t is not None:
        valid = (~reset_t).to(err.dtype)
        return (err * valid).sum() / valid.sum().clamp(min=1)
    return err.mean()
