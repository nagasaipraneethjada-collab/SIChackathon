
from pathlib import Path
import sys
import argparse
import time
import csv

import cv2
import numpy as np
import torch
import onnxruntime as ort

from edge_detection import combined_edges
from boundary_refinement import BoundaryRefinementNet

ROOT = Path(__file__).resolve().parents[1]

TEAM_ROOT = (
    Path(__file__).resolve().parents[2]
)

sys.path.append(str(TEAM_ROOT))

from motion.optical_flow import (
    compute_flow,
    flow_to_tensor
)

from scene_detection.histogram_cut import SceneCutDetector

MODEL_PATH = (
    TEAM_ROOT / "docs" / "temporal_v2"
    / "temporal_spatial_stream_v2.onnx"
)

parser = argparse.ArgumentParser()
parser.add_argument("--frames-dir", type=Path, default=(
    ROOT / "data" / "DAVIS" / "JPEGImages"
    / "Full-Resolution" / "blackswan"
))
parser.add_argument("--results-dir", type=Path,
                    default=ROOT / "results")
parser.add_argument("--scene-cuts", action="store_true",
                    help="Reset temporal memory at detected scene cuts")
args = parser.parse_args()

FRAMES_DIR = args.frames_dir
RESULTS_DIR = args.results_dir
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HEIGHT = 192
WIDTH = 256
FPS = 10

torch.manual_seed(42)

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

cv2.setNumThreads(1)

# Load teammates' trained model
session_options = ort.SessionOptions()

session_options.intra_op_num_threads = 1
session_options.inter_op_num_threads = 1

session_options.execution_mode = (
    ort.ExecutionMode.ORT_SEQUENTIAL
)

session_options.graph_optimization_level = (
    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
)

session = ort.InferenceSession(
    str(MODEL_PATH),
    sess_options=session_options,
    providers=["CPUExecutionProvider"]
)

# Load Person 3 refinement network
refiner = BoundaryRefinementNet().cpu()
weights = Path(__file__).resolve().parents[1] / "results" / "training_pilot" / "trained_refiner.pth"
refiner.load_state_dict(
    torch.load(weights, map_location="cpu", weights_only=True),
    strict=True
)
refiner.eval()

frame_paths = sorted(FRAMES_DIR.glob("*.jpg"))

if not frame_paths:
    raise RuntimeError(f"No video frames found in {FRAMES_DIR}")

print("\nIntegrated Video Inference")
print("-" * 50)
print("Device: CPU")
print("Total frames:", len(frame_paths))
print("Resolution:", HEIGHT, WIDTH)
print("Refinement model: TRAINED")

# Initialize temporal memory
h_prev = np.zeros(
    (1, 64, 6, 8), dtype=np.float32
)

previous_frame = None
cut_detector = SceneCutDetector(threshold=0.5) if args.scene_cuts else None
scene_cut_count = 0

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video_path = RESULTS_DIR / "comparison_video.mp4"

writer = cv2.VideoWriter(
    str(video_path),
    fourcc,
    FPS,
    (WIDTH * 3, HEIGHT)
)

if not writer.isOpened():
    raise RuntimeError("Could not open video writer")

stats = []

def make_overlay(bgr, saliency):
    saliency = np.clip(saliency, 0, 1)

    heatmap = cv2.applyColorMap(
        (saliency * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )

    return cv2.addWeighted(
        bgr, 0.6, heatmap, 0.4, 0
    )


def add_label(image, label):
    output = image.copy()

    cv2.rectangle(
        output, (0, 0),
        (WIDTH, 24), (0, 0, 0), -1
    )

    cv2.putText(
        output, label, (5, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42, (255, 255, 255), 1
    )

    return output


try:
    for index, path in enumerate(frame_paths):

        total_start = time.perf_counter()

        bgr = cv2.imread(str(path))

        if bgr is None:
            raise RuntimeError(
                f"Cannot read {path}"
            )

        bgr = cv2.resize(
            bgr, (WIDTH, HEIGHT),
            interpolation=cv2.INTER_AREA
        )

        rgb = cv2.cvtColor(
            bgr, cv2.COLOR_BGR2RGB
        )

        frame = np.ascontiguousarray(
            (rgb.astype(np.float32) / 255.0)
            .transpose(2, 0, 1)[None]
        )

        # Optical flow
        flow_start = time.perf_counter()

        is_cut = cut_detector.update(bgr) if cut_detector is not None else False

        if is_cut:
            scene_cut_count += 1
            print(f"Scene cut detected at frame {index + 1}")

        if previous_frame is None or is_cut:
            h_prev.fill(0.0)

            flow = np.zeros(
                (1, 2, 6, 8),
                dtype=np.float32
            )

            reset = np.array(
                [True], dtype=np.bool_
            )

        else:

            # Current -> previous
            raw_flow = compute_flow(
                bgr, previous_frame
            )

            flow = flow_to_tensor(
                raw_flow, 6, 8
            ).numpy()

            reset = np.array(
                [False], dtype=np.bool_
            )

        flow_ms = (
            time.perf_counter() - flow_start
        ) * 1000

        # Person 1 + Person 2 inference
        team_start = time.perf_counter()

        coarse, h_new = session.run(
            ["saliency", "h_new"],
            {
                "frame": frame,
                "flow": flow,
                "reset": reset,
                "h_prev": h_prev
            }
        )

        team_ms = (
            time.perf_counter() - team_start
        ) * 1000

        assert coarse.shape == (
            1, 1, HEIGHT, WIDTH
        )

        assert np.isfinite(coarse).all()
        assert np.isfinite(h_new).all()

        if coarse.min() < 0 or coarse.max() > 1:
            raise ValueError(
                "Unexpected saliency range"
            )

        # Update temporal memory
        h_prev = h_new
        previous_frame = bgr.copy()

        # Person 3 edge extraction
        edge_start = time.perf_counter()

        edges = combined_edges(rgb)

        image_tensor = torch.from_numpy(frame)

        coarse_tensor = torch.from_numpy(
            coarse.astype(np.float32)
        )

        edge_tensor = torch.from_numpy(
            edges.astype(np.float32)
        )[None, None]

        edge_ms = (
            time.perf_counter() - edge_start
        ) * 1000

        # Person 3 boundary refinement
        refine_start = time.perf_counter()

        with torch.inference_mode():

            outputs = refiner(
                image_tensor,
                coarse_tensor,
                edge_tensor
            )

        refine_ms = (
            time.perf_counter() - refine_start
        ) * 1000

        refined = (
            outputs["refined_saliency"]
            .squeeze().cpu().numpy()
        )

        coarse_map = coarse[0, 0]

        assert refined.shape == (HEIGHT, WIDTH)
        assert np.isfinite(refined).all()

        # Create comparison video
        original_panel = add_label(
            bgr, "Original Frame"
        )

        coarse_panel = add_label(
            make_overlay(bgr, coarse_map),
            "Team Saliency"
        )

        refined_panel = add_label(
            make_overlay(bgr, refined),
            "Person 3 - Trained"
        )

        comparison = np.hstack([
            original_panel,
            coarse_panel,
            refined_panel
        ])

        writer.write(comparison)

        total_ms = (
            time.perf_counter() - total_start
        ) * 1000

        change = float(
            np.abs(refined - coarse_map).mean()
        )

        stats.append([
            index + 1,
            path.name,
            flow_ms,
            team_ms,
            edge_ms,
            refine_ms,
            total_ms,
            change
        ])

        print(
            f"Frame {index + 1:02d}/"
            f"{len(frame_paths)} | "
            f"Team: {team_ms:.2f} ms | "
            f"Refinement: {refine_ms:.2f} ms | "
            f"Total: {total_ms:.2f} ms"
        )

finally:
    writer.release()

# Save performance statistics
csv_path = (
    RESULTS_DIR / "video_inference_stats.csv"
)

with open(csv_path, "w", newline="") as file:

    csv_writer = csv.writer(file)

    csv_writer.writerow([
        "frame",
        "filename",
        "flow_ms",
        "team_ms",
        "edge_ms",
        "refinement_ms",
        "total_ms",
        "mean_prediction_change"
    ])

    csv_writer.writerows(stats)

values = np.array(
    [row[2:] for row in stats],
    dtype=np.float64
)

averages = values.mean(axis=0)

print("\nVIDEO INFERENCE SUMMARY")
print("-" * 50)

print("Frames processed:", len(stats))
print("Scene-cut detection:", "enabled" if args.scene_cuts else "disabled")
print("Scene cuts detected:", scene_cut_count)
print(f"Average flow time: {averages[0]:.2f} ms")
print(f"Average team time: {averages[1]:.2f} ms")
print(f"Average edge time: {averages[2]:.2f} ms")
print(f"Average refinement: {averages[3]:.2f} ms")
print(f"Average total time: {averages[4]:.2f} ms")
print(f"Processing FPS: {1000 / averages[4]:.2f}")

print("Video saved:", video_path)
print("Statistics saved:", csv_path)

print("\nContinuous video inference successful!")
print("NOTE: Trained refinement checkpoint loaded successfully.")

