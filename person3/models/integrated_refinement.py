
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

from edge_detection import combined_edges
from boundary_refinement import BoundaryRefinementNet


ROOT = Path(__file__).resolve().parents[1]

HEIGHT = 192
WIDTH = 256

torch.manual_seed(42)

# Load original image
image_path = (
    ROOT / "data" / "DAVIS"
    / "JPEGImages" / "Full-Resolution"
    / "blackswan" / "00000.jpg"
)

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(image_path)

image = cv2.cvtColor(
    image, cv2.COLOR_BGR2RGB
)

image = cv2.resize(
    image, (WIDTH, HEIGHT),
    interpolation=cv2.INTER_AREA
)

# Load teammates' actual saliency prediction
saliency_path = (
    ROOT / "results" / "team_saliency.npy"
)

coarse = np.load(saliency_path)

assert coarse.shape == (1, 1, HEIGHT, WIDTH)
assert np.isfinite(coarse).all()

print("Raw saliency range:",
      coarse.min(), coarse.max())

# Check compatibility with probability input
if coarse.min() < 0 or coarse.max() > 1:
    raise ValueError(
        "Team saliency is outside [0, 1]. "
        "Check model output format."
    )

# Generate combined edge map
edges = combined_edges(image)

# Convert inputs to PyTorch tensors
image_tensor = torch.from_numpy(
    image.astype(np.float32) / 255.0
).permute(2, 0, 1).unsqueeze(0)

coarse_tensor = torch.from_numpy(
    coarse.astype(np.float32)
)

edge_tensor = torch.from_numpy(
    edges.astype(np.float32)
).unsqueeze(0).unsqueeze(0)

# Initialize Person 3 refinement network
device = torch.device("cpu")

model = BoundaryRefinementNet().to(device)

model.eval()

print("\nIntegrated Boundary Refinement Test")
print("-" * 45)

print("Device:", device)
print("RGB input:", image_tensor.shape)
print("Coarse saliency:", coarse_tensor.shape)
print("Edge input:", edge_tensor.shape)

# Run refinement
with torch.no_grad():

    start = time.perf_counter()

    outputs = model(
        image_tensor,
        coarse_tensor,
        edge_tensor
    )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

refined = outputs["refined_saliency"]
boundary = outputs["boundary"]

assert refined.shape == coarse_tensor.shape
assert boundary.shape == coarse_tensor.shape
assert torch.isfinite(refined).all()
assert torch.isfinite(boundary).all()

refined_map = refined.squeeze().cpu().numpy()

boundary_map = boundary.squeeze().cpu().numpy()

coarse_map = coarse.squeeze()

difference = np.abs(
    refined_map - coarse_map
)

# Print results
print("\nOutput shapes:")

print("Refined saliency:", refined.shape)
print("Predicted boundary:", boundary.shape)

print("Refined range:",
      refined.min().item(),
      refined.max().item())

print("Boundary range:",
      boundary.min().item(),
      boundary.max().item())

print("Mean prediction change:",
      difference.mean())

print("Refinement time:",
      round(elapsed, 2), "ms")

print("Trainable parameters:",
      sum(p.numel() for p in model.parameters()
          if p.requires_grad))

# Save output arrays
results_dir = ROOT / "results"

results_dir.mkdir(exist_ok=True)

np.save(
    results_dir / "untrained_refined_saliency.npy",
    refined_map
)

np.save(
    results_dir / "untrained_predicted_boundary.npy",
    boundary_map
)

# Visualize integrated output
fig, axes = plt.subplots(
    2, 3, figsize=(14, 8)
)

axes[0, 0].imshow(image)
axes[0, 0].set_title("Original Frame")

axes[0, 1].imshow(
    coarse_map, cmap="gray", vmin=0, vmax=1
)
axes[0, 1].set_title("Team Coarse Saliency")

axes[0, 2].imshow(
    edges, cmap="gray", vmin=0, vmax=1
)
axes[0, 2].set_title("Combined Edge Map")

axes[1, 0].imshow(
    refined_map, cmap="gray", vmin=0, vmax=1
)
axes[1, 0].set_title("Untrained Refined Saliency")

axes[1, 1].imshow(
    boundary_map, cmap="gray", vmin=0, vmax=1
)
axes[1, 1].set_title("Untrained Predicted Boundary")

axes[1, 2].imshow(
    difference, cmap="hot", vmin=0, vmax=1
)
axes[1, 2].set_title("Prediction Change")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

output_path = (
    results_dir / "integrated_refinement_test.png"
)

plt.savefig(output_path, dpi=150)

print("\nVisualization saved:", output_path)

print("Integration successful!")

print("NOTE: Refinement network is not trained yet.")

plt.show()
