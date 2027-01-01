
import hashlib
import time
from pathlib import Path
import argparse
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import pandas as pd
import torch

from models.spatial_model import SpatialSaliencyModel
from models.temporal_spatial import TemporalSpatialModel
from motion.optical_flow import compute_flow, flow_to_tensor
from scene_detection.histogram_cut import detect_cuts


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

torch.manual_seed(42)

parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data/DHF1K")
parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/reframe_optimization/portable_validation")
parser.add_argument("--video-ids", type=int, nargs="+")
parser.add_argument("--save-caches", action="store_true")
parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "results/reframe_optimization/cache")
args = parser.parse_args()

selected = args.device

if selected == "auto":
    if torch.cuda.is_available():
        selected = "cuda"
    elif torch.backends.mps.is_available():
        selected = "mps"
    else:
        selected = "cpu"

if selected == "cuda" and not torch.cuda.is_available():
    parser.error("CUDA unavailable")

if selected == "mps" and not torch.backends.mps.is_available():
    parser.error("MPS unavailable")

DEVICE = torch.device(selected)
DATA = args.data_root.resolve()
OUT = args.out.resolve()

VIDEOS = args.video_ids or [
    v for v in range(601, 651)
    if v not in {601, 603, 608}
]

assert len(set(VIDEOS)) == len(VIDEOS)
assert all(601 <= v <= 700 for v in VIDEOS)

print("Device:", DEVICE)
print("Dataset:", DATA)

MAX_FRAMES = 240
ALPHA = 0.15

SP_PATH = REPO_ROOT / Path(
    "docs/spatial_v1/weights/spatial_model_v1.pth"
)

TP_PATH = REPO_ROOT / Path(
    "docs/temporal_v2/weights/temporal_spatial_v2_seed0.pth"
)

SP_SHA = (
    "4269c9361cbfb1f8d4325e6dcc9ec6ccf"
    "121ecb2da9be92c338bd1e5ef8d88c1"
)

TP_SHA = (
    "93fe50c227514b403e0d7077b4ac6fc42"
    "f2b4b3ff9d551d629da78e28dd5ae2a"
)


# ============================================================
# CHECKPOINT VERIFICATION
# ============================================================

assert hashlib.sha256(
    SP_PATH.read_bytes()
).hexdigest() == SP_SHA

assert hashlib.sha256(
    TP_PATH.read_bytes()
).hexdigest() == TP_SHA



OUT.mkdir(parents=True, exist_ok=True)

assert not (OUT / "validation_summary.csv").exists(), (
    "Completed validation already exists."
)

print("===== LOADING MODELS =====")
print("Checkpoint verification: PASS")


def load_spatial():

    model = SpatialSaliencyModel(pretrained=False)

    model.load_state_dict(
        torch.load(
            SP_PATH,
            map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    return model


spatial = load_spatial().to(DEVICE).eval()

temporal = TemporalSpatialModel(
    load_spatial(),
    hid_ch=64
)

temporal.load_state_dict(
    torch.load(
        TP_PATH,
        map_location="cpu",
        weights_only=True
    )["model"],
    strict=True
)

temporal = temporal.to(DEVICE).eval()

mean = torch.tensor(
    [0.485, 0.456, 0.406],
    device=DEVICE
).view(1, 3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225],
    device=DEVICE
).view(1, 3, 1, 1)

print("Model loading: PASS")


# ============================================================
# CROP SELECTION
# ============================================================

def horizontal_distribution(sal, power=1):

    columns = (
        sal.astype(np.float64) ** power
    ).sum(axis=1)

    mass = columns.sum(
        axis=1,
        keepdims=True
    )

    assert np.all(mass > 0)

    return columns / mass


def crop_position(distribution, W, cw):

    xs = (
        np.arange(distribution.shape[1])
        * W / distribution.shape[1]
    )

    center = (
        distribution * xs
    ).sum(axis=1)

    return np.clip(
        center - cw / 2,
        0,
        W - cw
    )


def smooth(left, cuts):

    result = left.copy()
    cuts = set(cuts)

    for i in range(1, len(result)):

        if i not in cuts:

            result[i] = (
                ALPHA * left[i]
                + (1 - ALPHA) * result[i - 1]
            )

    return result


# ============================================================
# COVERAGE METRIC
# ============================================================

def coverage(columns, left, W, cw):

    left = np.clip(
        np.rint(left).astype(int),
        0,
        W - cw
    )

    prefix = np.concatenate([
        np.zeros((len(columns), 1)),
        np.cumsum(columns, axis=1)
    ], axis=1)

    idx = np.arange(len(columns))

    retained = (
        prefix[idx, left + cw]
        - prefix[idx, left]
    )

    total = columns.sum(axis=1)

    assert np.all(total > 0)

    return retained / total


# ============================================================
# VIDEO EVALUATION
# ============================================================

def evaluate_video(vid):

    cap = cv2.VideoCapture(
        str(DATA / "video" / f"{vid:03d}.AVI")
    )

    assert cap.isOpened()
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    assert fps > 0

    frames = []

    while len(frames) < MAX_FRAMES:

        ok, frame = cap.read()

        if not ok:
            break

        frames.append(frame)

    cap.release()

    N = len(frames)

    assert N == MAX_FRAMES

    H, W = frames[0].shape[:2]

    assert all(
        f.shape == frames[0].shape
        for f in frames
    )

    cw = int(round(H * 9 / 16))

    assert 0 < cw <= W

    small = [
        cv2.resize(
            f,
            (256, 192),
            interpolation=cv2.INTER_AREA
        )
        for f in frames
    ]

    del frames

    cuts, _ = detect_cuts(small)

    cuts = sorted(set(
        int(c) for c in cuts
        if 0 < int(c) < N
    ))

    # Optical flow

    flows = [torch.zeros(1, 2, 6, 8)]

    for i in range(1, N):

        flow = compute_flow(
            small[i],
            small[i - 1]
        )

        flows.append(
            flow_to_tensor(flow, 6, 8)
        )

    flows = torch.cat(flows).unsqueeze(0)

    # RGB preprocessing

    rgb = np.stack([
        f[..., ::-1] for f in small
    ]).copy()

    x = torch.from_numpy(rgb)
    x = x.permute(0, 3, 1, 2)
    x = x.float().div(255)

    reset = torch.zeros(
        1, N,
        dtype=torch.bool
    )

    reset[0, 0] = True

    for c in cuts:
        reset[0, c] = True

    # Model inference

    predictions = []

    with torch.inference_mode():

        for batch in x.split(8):

            batch = batch.to(DEVICE)

            predictions.append(
                spatial(
                    (batch - mean) / std
                ).cpu().numpy()
            )

        sal_sp = np.concatenate(
            predictions,
            axis=0
        )[:, 0]

        sal_tp = temporal(
            x.unsqueeze(0).to(DEVICE),
            flows.to(DEVICE),
            reset.to(DEVICE)
        )[0, :, 0].cpu().numpy()

    if DEVICE.type == "mps":
        torch.mps.synchronize()
    elif DEVICE.type == "cuda":
        torch.cuda.synchronize()

    for sal in (sal_sp, sal_tp):

        assert sal.shape == (N, 192, 256)
        assert np.isfinite(sal).all()
        assert sal.min() >= 0
        assert sal.max() <= 1

    # Six frozen crop configurations

    ps = horizontal_distribution(sal_sp)
    pt = horizontal_distribution(sal_tp)

    variants = {

        "A_spatial_cubic":
            crop_position(
                horizontal_distribution(sal_sp, 3),
                W, cw
            ),

        "B_temporal_cubic":
            crop_position(
                horizontal_distribution(sal_tp, 3),
                W, cw
            ),

        "C_spatial_linear_ema":
            smooth(
                crop_position(ps, W, cw),
                cuts
            ),

        "D_fusion_90_10":
            smooth(
                crop_position(
                    0.9 * ps + 0.1 * pt,
                    W, cw
                ),
                cuts
            ),

        "E_fusion_80_20":
            smooth(
                crop_position(
                    0.8 * ps + 0.2 * pt,
                    W, cw
                ),
                cuts
            ),

        "F_temporal_linear_ema":
            smooth(
                crop_position(pt, W, cw),
                cuts
            )
    }

    # Ground-truth annotations

    annotation = (
        DATA / "annotation" / f"{vid:04d}"
    )

    gt_columns = []
    fix_columns = []
    fixation_maps = []
    gt_small = []

    for i in range(N):

        filename = f"{i + 1:04d}.png"

        gt = cv2.imread(
            str(annotation / "maps" / filename),
            cv2.IMREAD_GRAYSCALE
        )

        fix = cv2.imread(
            str(annotation / "fixation" / filename),
            cv2.IMREAD_GRAYSCALE
        )

        assert gt is not None
        assert fix is not None
        assert gt.shape == fix.shape == (H, W)
        assert gt.max() > gt.min()
        assert np.isin(fix, [0, 1, 255]).all()
        assert np.count_nonzero(fix) > 0

        gt_columns.append(
            gt.sum(axis=0, dtype=np.float64)
        )

        if args.save_caches:
            fixation_maps.append(fix)

        fix_columns.append(
            (fix > 0).sum(
                axis=0,
                dtype=np.float64
            )
        )

        gt_small.append(
            cv2.resize(
                gt,
                (256, 192),
                interpolation=cv2.INTER_AREA
            ).astype(np.float32) / 255.0
        )

    gt_columns = np.stack(gt_columns)
    fix_columns = np.stack(fix_columns)
    gt_small = np.stack(gt_small)

    if args.save_caches:
        cache_dir = args.cache_dir.resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = cache_dir / f"video_{vid:03d}.npz"

        assert not cache.exists(), f"Cache already exists: {cache}"

        tmp = cache.with_suffix(".tmp.npz")

        np.savez_compressed(
            tmp,
            spatial=sal_sp,
            temporal=sal_tp,
            fixation_maps=np.stack(fixation_maps),
            frame_count=N,
            original_height=H,
            original_width=W,
            crop_width=cw,
            fps=fps,
            start_frame=0,
            cuts=np.asarray(cuts, dtype=np.int64),
            video_id=vid
        )

        tmp.replace(cache)
        print("Prediction cache saved:", cache)


    gt_left = crop_position(
        horizontal_distribution(gt_small, 3),
        W, cw
    )

    # Exclude scene-cut transitions from jitter

    valid_transitions = np.ones(
        N - 1,
        dtype=bool
    )

    valid_tracking = np.ones(
        N,
        dtype=bool
    )

    for c in cuts:

        valid_transitions[c - 1] = False
        valid_tracking[c] = False

    assert valid_transitions.any()
    assert valid_tracking.any()

    rows = []
    frame_rows = []

    for method, left in variants.items():

        assert np.isfinite(left).all()
        assert left.min() >= 0
        assert left.max() <= W - cw

        fix_cov = coverage(
            fix_columns, left, W, cw
        )

        gt_cov = coverage(
            gt_columns, left, W, cw
        )

        assert np.all(
            (fix_cov >= 0) & (fix_cov <= 1)
        )

        assert np.all(
            (gt_cov >= 0) & (gt_cov <= 1)
        )

        jitter = np.abs(
            np.diff(left)
        )[valid_transitions].mean()

        tracking = np.abs(
            left - gt_left
        )[valid_tracking].mean()

        rows.append({
            "video_id": vid,
            "method": method,
            "frames": N,
            "scene_cuts": len(cuts),
            "valid_transitions":
                int(valid_transitions.sum()),
            "fixation_coverage_pct":
                100 * fix_cov.mean(),
            "gt_saliency_coverage_pct":
                100 * gt_cov.mean(),
            "jitter_px": jitter,
            "tracking_error_px": tracking
        })

        for i in range(N):

            frame_rows.append({
                "video_id": vid,
                "method": method,
                "frame_index": i,
                "scene_cut": i in cuts,
                "crop_left": left[i],
                "gt_crop_left": gt_left[i],
                "fixation_coverage": fix_cov[i],
                "gt_saliency_coverage": gt_cov[i]
            })

    return rows, frame_rows


# ============================================================
# RUN ALL 47 VIDEOS
# ============================================================

def main():

    all_rows = []
    all_frames = []

    start = time.perf_counter()

    print("\n===== BROADER VALIDATION =====")

    for index, vid in enumerate(VIDEOS, 1):

        video_start = time.perf_counter()

        rows, frame_rows = evaluate_video(vid)

        all_rows.extend(rows)
        all_frames.extend(frame_rows)

        pd.DataFrame(rows).to_csv(
            OUT / f"video_{vid:03d}_summary.csv",
            index=False
        )

        pd.DataFrame(frame_rows).to_csv(
            OUT / f"video_{vid:03d}_frames.csv",
            index=False
        )

        elapsed = time.perf_counter() - start

        eta = elapsed / index * (
            len(VIDEOS) - index
        )

        print(
            f"[{index:02d}/{len(VIDEOS)}] "
            f"Video {vid}: PASS | "
            f"cuts={rows[0]['scene_cuts']} | "
            f"time={time.perf_counter()-video_start:.1f}s | "
            f"ETA={eta/60:.1f} min"
        )

        if DEVICE.type == "mps":
            torch.mps.empty_cache()
        elif DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    results = pd.DataFrame(all_rows)
    frames = pd.DataFrame(all_frames)

    assert len(results) == len(VIDEOS) * 6
    assert len(frames) == len(VIDEOS) * MAX_FRAMES * 6

    assert not results.duplicated(
        ["video_id", "method"]
    ).any()

    assert not frames.duplicated(
        ["video_id", "method", "frame_index"]
    ).any()

    results.to_csv(
        OUT / "validation_comparison.csv",
        index=False
    )

    frames.to_csv(
        OUT / "validation_trajectories.csv",
        index=False
    )

    summary = results.groupby(
        "method",
        as_index=False
    ).agg(
        videos=("video_id", "count"),
        mean_fixation_coverage_pct=(
            "fixation_coverage_pct", "mean"
        ),
        minimum_fixation_coverage_pct=(
            "fixation_coverage_pct", "min"
        ),
        median_fixation_coverage_pct=(
            "fixation_coverage_pct", "median"
        ),
        mean_gt_saliency_coverage_pct=(
            "gt_saliency_coverage_pct", "mean"
        ),
        mean_jitter_px=("jitter_px", "mean"),
        mean_tracking_error_px=(
            "tracking_error_px", "mean"
        )
    )

    summary.to_csv(
        OUT / "validation_summary.csv",
        index=False
    )

    print("\n===== PORTABLE VALIDATION SUMMARY =====")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\n===== PER-VIDEO FIXATION COVERAGE =====")

    print(
        results.pivot(
            index="video_id",
            columns="method",
            values="fixation_coverage_pct"
        ).round(2).to_string()
    )

    print("\n===== SCENE-CUT COVERAGE =====")

    cut_counts = results.drop_duplicates(
        "video_id"
    )[["video_id", "scene_cuts"]]

    print(
        cut_counts[
            cut_counts.scene_cuts > 0
        ].to_string(index=False)
    )

    print("\n===== FINAL RESULT =====")

    print("Videos:", len(VIDEOS))
    print("Unique frames:", len(VIDEOS) * MAX_FRAMES)
    print("Configurations: 6")
    print("Comparison rows:", len(results))
    print("Trajectory rows:", len(frames))
    print("Total scene cuts:", cut_counts.scene_cuts.sum())

    print(
        "Runtime seconds:",
        round(time.perf_counter() - start, 2)
    )

    print("Broader validation: PASS")


if __name__ == "__main__":
    main()
