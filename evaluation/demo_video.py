"""Render a side-by-side demo: saliency heatmap overlay + 9:16 auto-crop,
for the spatial model alone and for the temporal module.

Usage (from the repo root, venv active, PYTHONPATH=.):
  python evaluation/demo_video.py --video data/DHF1K/video/603.AVI --caption "Video 603: best case" --out results/demo_603.mp4
"""
import argparse
import os
import subprocess
import sys

import cv2
import numpy as np

RED = (60, 60, 230)
GREEN = (60, 200, 60)
PANEL_W = 480
LABEL_H = 34
CAP_H = 40


def heat_overlay(frame, sal, crop_left, cw):
    """Blend a per-frame-normalised saliency heatmap on the frame and draw the crop window."""
    H, W = frame.shape[:2]
    s = sal / (sal.max() + 1e-9)
    s = cv2.resize(s.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap((s * 255).astype(np.uint8), cv2.COLORMAP_JET).astype(np.float32)
    alpha = (0.75 * s)[..., None]
    out = (frame.astype(np.float32) * (1 - alpha) + heat * alpha).astype(np.uint8)
    x0 = int(round(crop_left))
    cv2.rectangle(out, (x0, 0), (x0 + cw - 1, H - 1), (255, 255, 255), 3)
    return out


def compose_row(frame, sal, crop_left, cw, label, color):
    H, W = frame.shape[:2]
    oh = int(round(PANEL_W * H / W))
    ov = cv2.resize(heat_overlay(frame, sal, crop_left, cw), (PANEL_W, oh), interpolation=cv2.INTER_AREA)
    x0 = int(round(crop_left))
    crop = frame[:, x0:x0 + cw]
    cwp = int(round(oh * cw / H))
    crop = cv2.resize(crop, (cwp, oh), interpolation=cv2.INTER_AREA)
    row = np.zeros((LABEL_H + oh, PANEL_W + 10 + cwp, 3), np.uint8)
    row[LABEL_H:, :PANEL_W] = ov
    row[LABEL_H:, PANEL_W + 10:] = crop
    cv2.putText(row, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
    return row


def compose(frame, sal_sp, sal_tp, l_sp, l_tp, cw, j_sp, j_tp, caption):
    r1 = compose_row(frame, sal_sp, l_sp, cw, f"Spatial model only  (crop jitter {j_sp:.1f} px/frame)", RED)
    r2 = compose_row(frame, sal_tp, l_tp, cw, f"With temporal module  (crop jitter {j_tp:.1f} px/frame)", GREEN)
    cap = np.zeros((CAP_H, r1.shape[1], 3), np.uint8)
    cv2.putText(cap, caption, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)
    return np.vstack([r1, r2, cap])


def to_h264(src, dst):
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        print("imageio-ffmpeg not installed; kept the mp4v file:", src)
        return src
    cmd = [ff, "-y", "-i", src, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23", dst]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("ffmpeg failed, kept mp4v file:", src)
        print(r.stderr[-400:])
        return src
    os.remove(src)
    return dst


def main():
    sys.path.insert(0, ".")
    import torch
    from models.spatial_model import SpatialSaliencyModel
    from models.temporal_spatial import TemporalSpatialModel
    from motion.optical_flow import compute_flow, flow_to_tensor
    from scene_detection.histogram_cut import detect_cuts

    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="data/DHF1K/video/603.AVI")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--ckpt", default="docs/temporal_v2/weights/temporal_spatial_v2_seed0.pth")
    ap.add_argument("--caption", default="")
    ap.add_argument("--out", default="results/demo.mp4")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def load(ckpt):
        sp = SpatialSaliencyModel(pretrained=False)
        sp.load_state_dict(torch.load("docs/spatial_v1/weights/spatial_model_v1.pth", map_location="cpu", weights_only=True))
        m = TemporalSpatialModel(sp, hid_ch=64)
        if ckpt:
            m.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
        return m.to(dev).eval()

    def run(m, small_bgr, flows, resets):
        rgb = np.stack([f[..., ::-1] for f in small_bgr]).copy()
        x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).to(dev)
        r = torch.zeros(1, len(small_bgr), dtype=torch.bool)
        for c in resets:
            r[0, c] = True
        with torch.no_grad():
            return m(x, flows, r.to(dev))[0, :, 0].cpu().numpy()

    XS = np.arange(256)[None, None, :]

    def centroid_x(sal):
        w = sal ** 3
        return (w * XS).sum(axis=(1, 2)) / (w.sum(axis=(1, 2)) + 1e-9)

    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    while len(frames) < a.n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    N = len(frames)
    H, W = frames[0].shape[:2]
    cw = int(round(H * 9 / 16))
    small = [cv2.resize(f, (256, 192), interpolation=cv2.INTER_AREA) for f in frames]
    cuts, _ = detect_cuts(small)
    print(f"{N} frames, crop {cw}x{H}, cuts at {cuts}")

    fl = [torch.zeros(1, 2, 6, 8)]
    for i in range(1, N):
        fl.append(flow_to_tensor(compute_flow(small[i], small[i - 1]), 6, 8))
    flows = torch.cat(fl).unsqueeze(0).to(dev)

    sal_sp = run(load(None), small, flows, [])
    sal_tp = run(load(a.ckpt), small, flows, cuts)
    left = lambda cx: np.clip(cx - cw / 2, 0, W - cw)
    l_sp = left(centroid_x(sal_sp) * W / 256)
    l_tp = left(centroid_x(sal_tp) * W / 256)

    skip = set(cuts)
    def jitter(l):
        d = np.abs(np.diff(l))
        keep = [i for i in range(len(d)) if (i + 1) not in skip]
        return float(d[keep].mean())
    j_sp, j_tp = jitter(l_sp), jitter(l_tp)
    print(f"crop jitter px/frame: spatial {j_sp:.2f}, temporal {j_tp:.2f} ({100 * (j_tp / j_sp - 1):+.0f}%)")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    tmp = a.out + ".tmp.mp4"
    vw = None
    for i, f in enumerate(frames):
        img = compose(f, sal_sp[i], sal_tp[i], l_sp[i], l_tp[i], cw, j_sp, j_tp, a.caption)
        if vw is None:
            vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
        vw.write(img)
    vw.release()
    final = to_h264(tmp, a.out)
    if final == tmp:
        os.replace(tmp, a.out)
        final = a.out
    print("video saved:", final)


if __name__ == "__main__":
    main()
