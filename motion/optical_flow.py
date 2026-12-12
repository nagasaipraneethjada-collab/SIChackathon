import cv2
import numpy as np
import torch
import torch.nn.functional as F


def compute_flow(frame_a, frame_b):
    """Farneback flow from frame_a to frame_b. Frames are BGR uint8 (H, W, 3).
    Returns (H, W, 2) float32: for each pixel in a, where it moved (dx, dy) in b."""
    gray_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        gray_a, gray_b, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )
    return flow.astype(np.float32)


def flow_to_tensor(flow, out_h, out_w):
    """(H, W, 2) numpy -> (1, 2, out_h, out_w) torch, with the flow values
    rescaled so they are in pixels of the NEW size (needed for feature maps)."""
    h, w = flow.shape[:2]
    t = torch.from_numpy(flow).permute(2, 0, 1).unsqueeze(0)
    t = F.interpolate(t, size=(out_h, out_w), mode="bilinear", align_corners=False)
    t[:, 0] *= out_w / w   # dx scales with width
    t[:, 1] *= out_h / h   # dy scales with height
    return t


def warp(prev, flow):
    """Warp prev (B, C, H, W) into the current frame using flow (B, 2, H, W).
    IMPORTANT: flow must be compute_flow(current, previous), i.e. current -> previous,
    so every pixel in the current frame knows where to look in the previous one."""
    b, _, h, w = prev.shape
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=prev.dtype, device=prev.device),
        torch.arange(w, dtype=prev.dtype, device=prev.device),
        indexing="ij",
    )
    x_new = xs.unsqueeze(0) + flow[:, 0]
    y_new = ys.unsqueeze(0) + flow[:, 1]
    # normalise to [-1, 1] for grid_sample
    x_new = 2.0 * x_new / (w - 1) - 1.0
    y_new = 2.0 * y_new / (h - 1) - 1.0
    grid = torch.stack((x_new, y_new), dim=-1)
    return F.grid_sample(prev, grid, mode="bilinear",
                         padding_mode="border", align_corners=True)


def flow_to_color(flow):
    """For visualising flow: (H, W, 2) -> BGR image."""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def in_bounds_mask(flow):
    """(B,2,H,W) flow current->previous -> (B,1,H,W) float, 1 where the source pixel is inside the image."""
    b, _, h, w = flow.shape
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=flow.dtype, device=flow.device),
        torch.arange(w, dtype=flow.dtype, device=flow.device),
        indexing="ij",
    )
    x_src = xs.unsqueeze(0) + flow[:, 0]
    y_src = ys.unsqueeze(0) + flow[:, 1]
    ok = (x_src >= 0) & (x_src <= w - 1) & (y_src >= 0) & (y_src <= h - 1)
    return ok.unsqueeze(1).to(flow.dtype)
