
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# Sobel edge detection
def sobel_edges(image):

    gray = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    grad_x = cv2.Sobel(
        gray, cv2.CV_32F, 1, 0, ksize=3
    )

    grad_y = cv2.Sobel(
        gray, cv2.CV_32F, 0, 1, ksize=3
    )

    magnitude = cv2.magnitude(
        grad_x, grad_y
    )

    magnitude = cv2.normalize(
        magnitude, None, 0, 1,
        cv2.NORM_MINMAX
    )

    return magnitude.astype(np.float32)


# Canny edge detection
def canny_edges(image, low=50, high=150):

    gray = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    edges = cv2.Canny(
        blurred, low, high
    )

    return edges.astype(np.float32) / 255.0


# Combine Sobel and Canny edge information
def combined_edges(image):

    sobel = sobel_edges(image)
    canny = canny_edges(image)

    combined = 0.6 * sobel + 0.4 * canny

    return np.clip(
        combined, 0, 1
    ).astype(np.float32)


# Test edge detection
if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parents[1]

    DATASET = ROOT / "data" / "DAVIS"

    image_path = (
        DATASET / "JPEGImages"
        / "Full-Resolution"
        / "blackswan" / "00000.jpg"
    )

    mask_path = (
        DATASET / "Annotations"
        / "Full-Resolution"
        / "blackswan" / "00000.png"
    )

    # Load image
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    image = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    mask = np.array(Image.open(mask_path))

    # Resize to match our dataset loader
    image = cv2.resize(
        image, (224, 224),
        interpolation=cv2.INTER_AREA
    )

    mask = cv2.resize(
        mask, (224, 224),
        interpolation=cv2.INTER_NEAREST
    )

    # Ground truth boundary for comparison
    binary_mask = (
        (mask > 0) & (mask != 255)
    ).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)

    gt_boundary = cv2.morphologyEx(
        binary_mask,
        cv2.MORPH_GRADIENT,
        kernel
    )

    void_region = cv2.dilate(
        (mask == 255).astype(np.uint8),
        kernel
    )

    gt_boundary[void_region > 0] = 0

    # Generate edge maps
    sobel = sobel_edges(image)
    canny = canny_edges(image)
    combined = combined_edges(image)

    # Visualize outputs
    fig, axes = plt.subplots(
        2, 3, figsize=(13, 9)
    )

    outputs = [
        (image, "Original Image"),
        (binary_mask, "Ground Truth Mask"),
        (gt_boundary, "Ground Truth Boundary"),
        (sobel, "Sobel Edges"),
        (canny, "Canny Edges"),
        (combined, "Combined Edge Map")
    ]

    for ax, (output, title) in zip(
        axes.flat, outputs
    ):

        if output.ndim == 3:
            ax.imshow(output)
        else:
            ax.imshow(
                output, cmap="gray",
                vmin=0, vmax=1
            )

        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()

    output_path = (
        ROOT / "results"
        / "edge_detection_results.png"
    )

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    plt.savefig(output_path, dpi=150)

    print("Edge detection successful!")
    print("Image shape:", image.shape)
    print("Sobel shape:", sobel.shape)
    print("Canny shape:", canny.shape)
    print("Combined shape:", combined.shape)

    print("Combined range:",
          combined.min(), combined.max())

    print("Result saved to:", output_path)

    plt.show()
