
"""Render original and corrected reframing using cached predictions."""

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np

from evaluation.demo_video import compose_row, to_h264


ROOT = REPO_ROOT / "results/reframe_optimization"

DATA = REPO_ROOT / "data/DHF1K"

ALPHA = 0.15
SPATIAL_WEIGHT = 0.80
TEMPORAL_WEIGHT = 0.20


def normalize_mass(sal):

    sal = sal.astype(np.float64)

    mass = sal.sum(
        axis=(1, 2),
        keepdims=True
    )

    assert np.all(mass > 0)

    return sal / mass


def crop_position(sal, width, crop_width, power=1):

    weights = sal.astype(np.float64) ** power

    columns = weights.sum(axis=1)

    mass = columns.sum(axis=1)

    assert np.all(mass > 0)

    xs = (
        np.arange(columns.shape[1])
        * width / columns.shape[1]
    )

    centers = (
        columns * xs
    ).sum(axis=1) / mass

    return np.clip(
        centers - crop_width / 2,
        0,
        width - crop_width
    )


def smooth_crop(left, cuts):

    result = left.copy()

    for i in range(1, len(result)):

        if i not in cuts:

            result[i] = (
                ALPHA * left[i]
                + (1 - ALPHA) * result[i - 1]
            )

    return result


def crop_jitter(left, cuts):

    valid = np.array([
        i not in cuts
        for i in range(1, len(left))
    ], dtype=bool)

    assert valid.any()

    return float(
        np.abs(np.diff(left))[valid].mean()
    )


def fixation_coverage(fixations, left, cw):

    values = []

    for i, fixation in enumerate(fixations):

        x0 = int(round(left[i]))

        total = np.count_nonzero(fixation)

        assert total > 0

        retained = np.count_nonzero(
            fixation[:, x0:x0 + cw]
        )

        values.append(retained / total)

    return 100 * float(np.mean(values))


def main():
    global ROOT, DATA

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video-id",
        type=int,
        default=601
    )

    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--results-root", type=Path, default=ROOT)
    parser.add_argument("--strict-parity", action="store_true")
    args = parser.parse_args()

    DATA = args.data_root.resolve()
    ROOT = args.results_root.resolve()

    vid = args.video_id

    cache = (
        ROOT / "cache"
        / f"video_{vid:03d}.npz"
    )

    assert cache.is_file(), (
        f"Missing prediction cache: {cache}"
    )

    print("===== LOADING CACHED PREDICTIONS =====")

    with np.load(cache, allow_pickle=False) as z:

        spatial = z["spatial"]
        temporal = z["temporal"]
        fixations = z["fixation_maps"]

        N = int(z["frame_count"])
        H = int(z["original_height"])
        W = int(z["original_width"])
        cw = int(z["crop_width"])
        fps = float(z["fps"])
        start = int(z["start_frame"])

        cuts = set(
            int(c) for c in z["cuts"].tolist()
        )

        assert int(z["video_id"]) == vid

    assert spatial.shape == (N, 192, 256)
    assert temporal.shape == spatial.shape
    assert fixations.shape == (N, H, W)

    for sal in (spatial, temporal):

        assert np.isfinite(sal).all()
        assert sal.min() >= 0
        assert sal.max() <= 1

    assert cw == int(round(H * 9 / 16))
    assert fps > 0

    print("Prediction cache: PASS")
    print("Video:", vid)
    print("Frames:", N)
    print("Original dimensions:", W, "x", H)
    print("Crop dimensions:", cw, "x", H)
    print("Scene cuts:", sorted(cuts))

    # Original crop-selection algorithms.

    left_sp = crop_position(
        spatial, W, cw, power=3
    )

    left_tp = crop_position(
        temporal, W, cw, power=3
    )

    # Corrected crop-selection algorithm.

    fused = (
        SPATIAL_WEIGHT * normalize_mass(spatial)
        + TEMPORAL_WEIGHT * normalize_mass(temporal)
    )

    assert np.allclose(
        fused.sum(axis=(1, 2)),
        1.0
    )

    left_fused = smooth_crop(
        crop_position(fused, W, cw),
        cuts
    )

    variants = [
        (
            "Original spatial",
            spatial,
            left_sp,
            (60, 60, 230)
        ),
        (
            "Original temporal",
            temporal,
            left_tp,
            (60, 190, 230)
        ),
        (
            "80:20 fusion + EMA",
            fused,
            left_fused,
            (60, 220, 60)
        )
    ]

    print("\n===== REFRAMING METRICS =====")

    labels = []

    for name, sal, left, color in variants:

        assert np.isfinite(left).all()
        assert left.min() >= 0
        assert left.max() <= W - cw

        jitter = crop_jitter(left, cuts)

        coverage = fixation_coverage(
            fixations, left, cw
        )

        print(
            f"{name}: "
            f"fixation coverage={coverage:.4f}% | "
            f"jitter={jitter:.4f} px/frame"
        )

        labels.append(
            f"{name} | Fix {coverage:.1f}%"
            f" | Jitter {jitter:.2f}"
        )

    # Verify the original diagnostic result for 601.

    if vid == 601:

        expected = [
            4.2509,
            0.8310,
            82.5041
        ]

        for (_, _, left, _), target in zip(
            variants, expected
        ):

            actual = fixation_coverage(
                fixations, left, cw
            )

            print(f"Original reference: {target:.4f}% | Reproduced: {actual:.4f}%")
            if args.strict_parity:
                assert abs(actual - target) < 0.02, (
                    f"Coverage mismatch: {actual} vs {target}"
                )

        print("Reference comparison completed")

    # Render using the team's existing row compositor.

    out_dir = ROOT / "corrected_demos"

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    out = out_dir / f"corrected_{vid:03d}.mp4"

    tmp = out_dir / f"corrected_{vid:03d}_tmp.mp4"

    assert not out.exists(), (
        f"Output already exists: {out}"
    )

    assert not tmp.exists(), (
        f"Temporary output already exists: {tmp}"
    )

    source = (
        DATA / "video" / f"{vid:03d}.AVI"
    )

    cap = cv2.VideoCapture(str(source))

    assert cap.isOpened()

    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    writer = None
    written = 0

    print("\n===== RENDERING DEMONSTRATION =====")

    try:

        for i in range(N):

            ok, frame = cap.read()

            assert ok, (
                f"Decode failure at frame {i}"
            )

            assert frame.shape[:2] == (H, W)

            rows = []

            for k, (_, sal, left, color) in enumerate(
                variants
            ):

                row = compose_row(
                    frame,
                    sal[i],
                    left[i],
                    cw,
                    labels[k],
                    color
                )

                rows.append(row)

            canvas = np.vstack(rows)

            footer = np.zeros(
                (40, canvas.shape[1], 3),
                dtype=np.uint8
            )

            cv2.putText(
                footer,
                f"DHF1K {vid} | Frame {i+1}/{N}"
                " | Cut-aware crop smoothing",
                (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (230, 230, 230),
                1,
                cv2.LINE_AA
            )

            canvas = np.vstack([
                canvas, footer
            ])

            # Ensure codec-compatible even dimensions.

            canvas = cv2.copyMakeBorder(
                canvas,
                0, canvas.shape[0] % 2,
                0, canvas.shape[1] % 2,
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0)
            )

            if writer is None:

                writer = cv2.VideoWriter(
                    str(tmp),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (
                        canvas.shape[1],
                        canvas.shape[0]
                    )
                )

                assert writer.isOpened()

            writer.write(canvas)

            written += 1

            if written % 60 == 0:

                print(
                    f"Rendered {written}/{N} frames"
                )

    finally:

        cap.release()

        if writer is not None:
            writer.release()

    assert written == N

    final = to_h264(
        str(tmp),
        str(out)
    )

    if Path(final) == tmp:

        tmp.replace(out)

    assert out.is_file()
    assert out.stat().st_size > 0

    # Decode the completed video for verification.

    check = cv2.VideoCapture(str(out))

    assert check.isOpened()

    decoded = 0

    while True:

        ok, frame = check.read()

        if not ok:
            break

        decoded += 1

    check.release()

    assert decoded == N, (
        f"Output frame mismatch: {decoded} vs {N}"
    )

    print("\n===== FINAL RESULT =====")
    print("Rendered frames:", written)
    print("Verified output frames:", decoded)
    print("Output size MiB:", round(
        out.stat().st_size / 1024**2, 3
    ))
    print("Saved:", out)
    print("Corrected demonstration: PASS")


if __name__ == "__main__":
    main()
