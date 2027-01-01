from pathlib import Path
import sys
import time
import csv
import random

import cv2
import numpy as np
import torch
import onnxruntime as ort

from PIL import Image
from torch.utils.data import DataLoader

from boundary_refinement import BoundaryRefinementNet
from edge_detection import combined_edges
from losses import BoundaryRefinementLoss

ROOT = Path(__file__).resolve().parents[1]
TEAM_ROOT = ROOT.parent

sys.path.insert(0, str(TEAM_ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

from motion.optical_flow import compute_flow, flow_to_tensor
from metrics import boundary_metrics, segmentation_metrics

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
cv2.setNumThreads(1)

H, W = 192, 256
EPOCHS = 3
BATCH_SIZE = 2
LR = 0.001

DATA = ROOT / "data" / "DAVIS"
RESULTS = ROOT / "results" / "training_pilot"
RESULTS.mkdir(parents=True, exist_ok=True)

TRAIN_VIDEOS = [
    "bear",
    "bmx-bumps",
    "boat",
    "boxing-fisheye",
    "breakdance-flare"
]

VAL_VIDEOS = [
    "bike-packing",
    "blackswan",
    "bmx-trees"
]

KERNEL = np.ones((3, 3), np.uint8)

assert not set(TRAIN_VIDEOS) & set(VAL_VIDEOS)

for split, videos in [
    ("train", TRAIN_VIDEOS),
    ("val", VAL_VIDEOS)
]:
    allowed = set(
        (DATA / "ImageSets" / "2017" /
         f"{split}.txt").read_text().split()
    )
    assert set(videos).issubset(allowed)

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
options.graph_optimization_level = (
    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
)

session = ort.InferenceSession(
    str(TEAM_ROOT / "docs" / "temporal_v2" /
        "temporal_spatial_stream_v2.onnx"),
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

def tensor_map(array):
    return torch.from_numpy(
        array.astype(np.float32)
    ).unsqueeze(0)

def extract_boundary(mask):
    return cv2.morphologyEx(
        mask.astype(np.uint8),
        cv2.MORPH_GRADIENT,
        KERNEL
    )

def cache_samples(videos, frames_per_video, split):
    samples = []

    for video in videos:
        folder = DATA / "JPEGImages" / "Full-Resolution" / video
        mask_folder = DATA / "Annotations" / "Full-Resolution" / video

        paths = sorted(folder.glob("*.jpg"))[:frames_per_video]

        assert len(paths) == frames_per_video, video

        h_prev = np.zeros((1, 64, 6, 8), dtype=np.float32)
        previous = None

        for index, path in enumerate(paths):
            bgr = cv2.imread(str(path))

            if bgr is None:
                raise RuntimeError(f"Cannot read {path}")

            bgr = cv2.resize(
                bgr, (W, H),
                interpolation=cv2.INTER_AREA
            )

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            frame = np.ascontiguousarray(
                (rgb.astype(np.float32) / 255.0)
                .transpose(2, 0, 1)[None]
            )

            if previous is None:
                flow = np.zeros(
                    (1, 2, 6, 8), dtype=np.float32
                )
                reset = np.array([True], dtype=np.bool_)
            else:
                flow = flow_to_tensor(
                    compute_flow(bgr, previous), 6, 8
                ).numpy()
                reset = np.array([False], dtype=np.bool_)

            coarse, h_prev = session.run(
                ["saliency", "h_new"],
                {
                    "frame": frame,
                    "flow": flow,
                    "reset": reset,
                    "h_prev": h_prev
                }
            )

            previous = bgr.copy()

            assert coarse.shape == (1, 1, H, W)
            assert np.isfinite(coarse).all()
            assert np.isfinite(h_prev).all()
            assert coarse.min() >= 0 and coarse.max() <= 1

            edges = combined_edges(rgb)

            mask_path = mask_folder / f"{path.stem}.png"

            with Image.open(mask_path) as annotation:
                labels = np.array(annotation)

            assert labels.ndim == 2

            labels = cv2.resize(
                labels, (W, H),
                interpolation=cv2.INTER_NEAREST
            )

            valid = (labels != 255).astype(np.uint8)

            mask = (
                (labels > 0) & (labels != 255)
            ).astype(np.uint8)

            boundary = extract_boundary(mask)

            void_region = cv2.dilate(
                (labels == 255).astype(np.uint8),
                KERNEL
            )

            boundary_valid = (
                void_region == 0
            ).astype(np.uint8)

            boundary[void_region > 0] = 0

            samples.append({
                "image": torch.from_numpy(frame[0]),
                "coarse": torch.from_numpy(
                    coarse[0].astype(np.float32)
                ),
                "edges": tensor_map(edges),
                "mask": tensor_map(mask),
                "boundary": tensor_map(boundary),
                "valid": tensor_map(valid),
                "boundary_valid": tensor_map(boundary_valid),
                "video": video,
                "filename": path.name
            })

        print(
            f"{split}: {video} - {len(paths)} frames cached",
            flush=True
        )

    return samples

start = time.perf_counter()

print("\nDAVIS BOUNDARY REFINEMENT PILOT")
print("=" * 55)
print("Device: CPU")
print("Resolution:", H, W)
print("Epochs:", EPOCHS)
print("Caching frozen team model predictions...\n", flush=True)

train_samples = cache_samples(TRAIN_VIDEOS, 20, "train")
val_samples = cache_samples(VAL_VIDEOS, 10, "val")

print("\nTraining frames:", len(train_samples))
print("Validation frames:", len(val_samples))

loader = DataLoader(
    train_samples,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(42)
)

model = BoundaryRefinementNet().cpu()
criterion = BoundaryRefinementLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

def score(prediction, sample):
    binary = (
        prediction.squeeze().detach().cpu().numpy() >= 0.5
    ).astype(np.uint8)

    boundary = tensor_map(
        extract_boundary(binary)
    ).unsqueeze(0)

    fscore = boundary_metrics(
        boundary,
        sample["boundary"].unsqueeze(0),
        sample["boundary_valid"].unsqueeze(0),
        tolerance=2
    )["Boundary_Fscore"]

    iou = segmentation_metrics(
        prediction.reshape(1, 1, H, W),
        sample["mask"].unsqueeze(0),
        sample["valid"].unsqueeze(0)
    )["IoU"]

    return fscore, iou

baseline = [
    score(sample["coarse"], sample)
    for sample in val_samples
]

print(
    f"\nBaseline boundary F-score: "
    f"{np.mean([x[0] for x in baseline]):.6f}",
    flush=True
)

print("\nStarting training...", flush=True)

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    epoch_start = time.perf_counter()

    for step, batch in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)

        outputs = model(
            batch["image"],
            batch["coarse"],
            batch["edges"]
        )

        loss = criterion(outputs, batch)["total_loss"]

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if step % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Batch {step}/{len(loader)} | "
                f"Loss {loss.item():.6f}",
                flush=True
            )

    print(
        f"Epoch {epoch + 1} complete | "
        f"Mean loss: {running_loss / len(loader):.6f} | "
        f"Time: {time.perf_counter() - epoch_start:.1f}s",
        flush=True
    )

weights_path = RESULTS / "trained_refiner.pth"
torch.save(model.state_dict(), weights_path)

model.eval()
rows = []

with torch.no_grad():
    for sample, (base_f, base_iou) in zip(
        val_samples, baseline
    ):
        output = model(
            sample["image"].unsqueeze(0),
            sample["coarse"].unsqueeze(0),
            sample["edges"].unsqueeze(0)
        )

        refined = output["refined_saliency"]
        refined_f, refined_iou = score(refined, sample)

        rows.append({
            "video": sample["video"],
            "frame": sample["filename"],
            "baseline_fscore": base_f,
            "refined_fscore": refined_f,
            "baseline_iou": base_iou,
            "refined_iou": refined_iou
        })

csv_path = RESULTS / "boundary_comparison.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(
        file, fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)

def mean_metric(items, key):
    return float(np.mean([row[key] for row in items]))

base_f = mean_metric(rows, "baseline_fscore")
refined_f = mean_metric(rows, "refined_fscore")

print("\n" + "=" * 55)
print("FINAL BOUNDARY REFINEMENT RESULTS")
print("=" * 55)
print("Training videos:", ", ".join(TRAIN_VIDEOS))
print("Validation videos:", ", ".join(VAL_VIDEOS))
print("Training frames:", len(train_samples))
print("Validation frames:", len(val_samples))
print("Epochs:", EPOCHS)
print("Boundary tolerance: 2 pixels")
print("Mask threshold: 0.5")

print("\nPer-video results:")

for video in VAL_VIDEOS:
    subset = [r for r in rows if r["video"] == video]

    print(
        f"{video}: "
        f"{mean_metric(subset, 'baseline_fscore'):.6f}"
        f" -> "
        f"{mean_metric(subset, 'refined_fscore'):.6f}"
    )

print("\nOverall results:")
print(f"Without refinement F-score: {base_f:.6f}")
print(f"With refinement F-score:    {refined_f:.6f}")
print(f"Change: {(refined_f - base_f) * 100:+.3f} percentage points")

print(
    f"Baseline IoU: "
    f"{mean_metric(rows, 'baseline_iou'):.6f}"
)

print(
    f"Refined IoU: "
    f"{mean_metric(rows, 'refined_iou'):.6f}"
)

print(f"\nTotal time: {time.perf_counter() - start:.1f}s")
print("Weights saved:", weights_path)
print("Results saved:", csv_path)
print("Preliminary DAVIS binary foreground experiment.")
print("Not an official full DAVIS benchmark.")
print("TRAINING AND EVALUATION COMPLETE")
