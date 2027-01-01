
from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort
import matplotlib.pyplot as plt

from edge_detection import combined_edges


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "temporal_v2"
    / "temporal_spatial_stream_v2.onnx"
)

IMAGE_PATH = (
    ROOT / "data" / "DAVIS"
    / "JPEGImages"
    / "Full-Resolution"
    / "blackswan" / "00000.jpg"
)

HEIGHT = 192
WIDTH = 256

# Load trained team model
session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

print("\nTeam Model Inference")
print("-" * 45)

# Load original image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

image = cv2.cvtColor(
    image, cv2.COLOR_BGR2RGB
)

image = cv2.resize(
    image,
    (WIDTH, HEIGHT),
    interpolation=cv2.INTER_AREA
)

# Prepare RGB input
frame = image.astype(np.float32) / 255.0

frame = np.ascontiguousarray(
    frame.transpose(2, 0, 1)[None, ...]
)

# Initialize motion and temporal memory
flow = np.zeros(
    (1, 2, 6, 8), dtype=np.float32
)

h_prev = np.zeros(
    (1, 64, 6, 8), dtype=np.float32
)

reset = np.array([True], dtype=np.bool_)

# Prepare model inputs
inputs = {
    "frame": frame,
    "flow": flow,
    "reset": reset,
    "h_prev": h_prev
}

# Warm up the model
session.run(
    ["saliency", "h_new"], inputs
)

# Run inference
start = time.perf_counter()

saliency, h_new = session.run(
    ["saliency", "h_new"], inputs
)

elapsed = (
    time.perf_counter() - start
) * 1000

assert saliency.shape == (1, 1, HEIGHT, WIDTH)
assert np.isfinite(saliency).all()
assert np.isfinite(h_new).all()

saliency_map = saliency[0, 0]

# Generate our edge map
edges = combined_edges(image)

# Create visualization heatmap
display_map = cv2.normalize(
    saliency_map,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)

heatmap = cv2.applyColorMap(
    display_map,
    cv2.COLORMAP_JET
)

heatmap = cv2.cvtColor(
    heatmap, cv2.COLOR_BGR2RGB
)

overlay = cv2.addWeighted(
    image, 0.6,
    heatmap, 0.4,
    0
)

# Display model information
print("Input frame:", frame.shape)
print("Saliency output:", saliency.shape)
print("Hidden state:", h_new.shape)
print("Edge map:", edges.shape)

print("Saliency minimum:", saliency.min())
print("Saliency maximum:", saliency.max())
print("Saliency mean:", saliency.mean())

print(
    "Inference time:",
    round(elapsed, 2),
    "ms"
)

# Save actual saliency values
results_dir = ROOT / "results"
results_dir.mkdir(exist_ok=True)

np.save(
    results_dir / "team_saliency.npy",
    saliency
)

# Visualize results
fig, axes = plt.subplots(
    2, 3, figsize=(14, 8)
)

axes[0, 0].imshow(image)
axes[0, 0].set_title("Original Frame")

axes[0, 1].imshow(
    saliency_map, cmap="gray"
)
axes[0, 1].set_title("Team Saliency Prediction")

axes[0, 2].imshow(heatmap)
axes[0, 2].set_title("Saliency Heatmap")

axes[1, 0].imshow(
    edges, cmap="gray", vmin=0, vmax=1
)
axes[1, 0].set_title("Person 3 Combined Edges")

axes[1, 1].imshow(overlay)
axes[1, 1].set_title("Saliency Overlay")

axes[1, 2].imshow(
    saliency_map, cmap="inferno"
)
axes[1, 2].set_title("Attention Distribution")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

output_path = (
    results_dir / "team_model_inference.png"
)

plt.savefig(output_path, dpi=150)

print("\nSaliency array saved successfully!")
print("Visualization saved to:", output_path)
print("Team model inference successful!")

plt.show()

