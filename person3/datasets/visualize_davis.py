
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# 1. Define dataset paths
ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "DAVIS"

RESOLUTION = "Full-Resolution"
SEQUENCE = "blackswan"
FRAME = "00000"

image_path = (
    DATASET / "JPEGImages" / RESOLUTION
    / SEQUENCE / f"{FRAME}.jpg"
)

mask_path = (
    DATASET / "Annotations" / RESOLUTION
    / SEQUENCE / f"{FRAME}.png"
)

# 2. Check files
if not image_path.exists():
    raise FileNotFoundError(image_path)

if not mask_path.exists():
    raise FileNotFoundError(mask_path)

# 3. Load original image
image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Unable to read image")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 4. Load ground truth mask
mask = np.array(Image.open(mask_path))

print("Original image shape:", image.shape)
print("Original mask shape:", mask.shape)
print("Unique mask labels:", np.unique(mask))

# 5. Resize for efficient processing
WIDTH = 480
HEIGHT = round(image.shape[0] * WIDTH / image.shape[1])

image = cv2.resize(
    image, (WIDTH, HEIGHT),
    interpolation=cv2.INTER_AREA
)

mask = cv2.resize(
    mask, (WIDTH, HEIGHT),
    interpolation=cv2.INTER_NEAREST
)

# 6. Convert mask into binary foreground
binary_mask = (
    (mask > 0) & (mask != 255)
).astype(np.uint8) * 255

# 7. Extract object boundaries
kernel = np.ones((3, 3), np.uint8)

boundary = cv2.morphologyEx(
    binary_mask,
    cv2.MORPH_GRADIENT,
    kernel
)

# Ignore boundaries around void regions
void_region = cv2.dilate(
    (mask == 255).astype(np.uint8), kernel
)
boundary[void_region > 0] = 0

# 8. Overlay boundaries on original image
overlay = image.copy()
overlay[boundary > 0] = [255, 0, 0]

# 9. Visualize all four outputs
fig, axes = plt.subplots(1, 4, figsize=(16, 5))

axes[0].imshow(image)
axes[0].set_title("Original Frame")

axes[1].imshow(binary_mask, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Ground Truth Mask")

axes[2].imshow(boundary, cmap="gray", vmin=0, vmax=255)
axes[2].set_title("Object Boundary")

axes[3].imshow(overlay)
axes[3].set_title("Boundary Overlay")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

# 10. Save output
output_path = ROOT / "results" / "davis_visualization.png"

output_path.parent.mkdir(
    parents=True, exist_ok=True
)

plt.savefig(output_path, dpi=150)

print("\nDataset loaded successfully!")
print("Resized image shape:", image.shape)
print("Resized mask shape:", mask.shape)
print("Boundary pixels:", np.count_nonzero(boundary))
print("Result saved to:", output_path)

plt.show()
