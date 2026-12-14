# Spatial Model Integration Guide

## 1. Purpose

This document describes how to integrate the trained spatial saliency model with the motion-aware temporal module and subsequent boundary refinement module.

The spatial model has already been trained on SALICON 2017. Retraining on SALICON is not required for initial temporal integration.

## 2. Available Model Weights

All exported weights are CPU-compatible FP32 PyTorch state dictionaries.

| File | Purpose |
|---|---|
| `spatial_model_v1.pth` | Complete spatial model |
| `spatial_encoder_v1.pth` | Independent spatial encoder |
| `spatial_decoder_v1.pth` | Independent spatial decoder |
| `model_metadata.json` | Architecture, preprocessing and checksum information |

Location:

```text
docs/spatial_v1/weights/
```

The exported weights correspond to the best validation checkpoint at epoch 15.

## 3. Required Source Files

```text
models/spatial.py
models/decoder.py
models/spatial_model.py
utils/preprocessing.py
```

Run integration scripts from the repository root.

## 4. Device Selection

```python
import torch

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Using device:", device)
```

## 5. Loading the Complete Spatial Model

```python
import torch

from models.spatial_model import SpatialSaliencyModel

model = SpatialSaliencyModel(pretrained=False)

state_dict = torch.load(
    "docs/spatial_v1/weights/spatial_model_v1.pth",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict, strict=True)

model = model.to(device)
model.eval()
```

Use `pretrained=False` because the exported state dictionary already contains the trained encoder and decoder weights.

No additional ImageNet weight download is required.

## 6. Image Preprocessing

```python
from PIL import Image
from utils.preprocessing import preprocess_image

with Image.open("path/to/frame.jpg") as image:
    frame = preprocess_image(image)

frame = frame.unsqueeze(0).to(device)

print(frame.shape)
```

Expected shape:

```text
[1, 3, 192, 256]
```

Preprocessing requirements:

- RGB colour format.
- Input resolution: 192 × 256 (height × width).
- Bilinear resizing with antialiasing.
- Pixel conversion to floating-point values in [0, 1].
- ImageNet normalization.

Mean:

```python
[0.485, 0.456, 0.406]
```

Standard deviation:

```python
[0.229, 0.224, 0.225]
```

OpenCV video frames must be converted from BGR to RGB before applying the spatial preprocessing pipeline.

```python
import cv2
from PIL import Image

rgb_frame = cv2.cvtColor(
    bgr_frame,
    cv2.COLOR_BGR2RGB
)

image = Image.fromarray(rgb_frame)

frame_tensor = preprocess_image(image)
frame_tensor = frame_tensor.unsqueeze(0).to(device)
```

For non-4:3 video frames, the team must agree on a consistent resizing or padding strategy. Optical flow, saliency targets and spatial features must remain geometrically aligned.

## 7. Complete Spatial Inference

```python
with torch.inference_mode():
    prediction = model(frame)

print(prediction.shape)
print(prediction.min().item())
print(prediction.max().item())
```

Expected output:

```text
[1, 1, 192, 256]
```

The output represents a continuous saliency map with values between 0 and 1.

It is not a binary segmentation mask.

## 8. Loading Encoder and Decoder Independently

```python
from models.spatial import SpatialEncoder
from models.decoder import SpatialDecoder

encoder = SpatialEncoder(pretrained=False)

decoder = SpatialDecoder(in_channels=576)

encoder.load_state_dict(
    torch.load(
        "docs/spatial_v1/weights/spatial_encoder_v1.pth",
        map_location="cpu",
        weights_only=True
    ),
    strict=True
)

decoder.load_state_dict(
    torch.load(
        "docs/spatial_v1/weights/spatial_decoder_v1.pth",
        map_location="cpu",
        weights_only=True
    ),
    strict=True
)

encoder = encoder.to(device)
decoder = decoder.to(device)

encoder.eval()
decoder.eval()
```

## 9. Extracting Spatial Features

```python
with torch.inference_mode():
    features = encoder(frame)

print(features.shape)
```

Expected shape:

```text
[B, 576, 6, 8]
```

The encoder has an output stride of 32.

## 10. Decoding Spatial Features

```python
with torch.inference_mode():
    saliency = decoder(
        features,
        output_size=(192, 256)
    )

print(saliency.shape)
```

Expected shape:

```text
[B, 1, 192, 256]
```

## 11. Temporal Module Integration

The proposed temporal module is inserted between spatial feature extraction and saliency decoding.

Conceptual pipeline:

```text
Current video frame
        |
Spatial encoder
        |
Current spatial features
        |
Motion-aware temporal refinement
        |
Refined spatial features
        |
Spatial decoder
        |
Predicted saliency map
```

Conceptual implementation:

```python
features = model.encode(frame_tensor)

# Replace this identity operation with the
# implemented motion-aware temporal module.
refined_features = features

prediction = model.decode(
    refined_features,
    output_size=(192, 256)
)
```

The identity operation is only an integration placeholder. It does not implement temporal refinement.

The existing decoder expects 576 input channels.

If the temporal module uses a different hidden dimension, its output must be projected back to 576 channels or integrated at a compatible intermediate decoder stage.

## 12. Recommended Channel Compression

Direct ConvGRU processing with 576 input and hidden channels can substantially increase the model parameter count.

A possible lightweight design is:

```text
Spatial features
[B, 576, 6, 8]
        |
1 × 1 channel projection
[B, 128, 6, 8]
        |
Motion-aware ConvGRU
[B, 128, 6, 8]
        |
1 × 1 output projection
[B, 576, 6, 8]
        |
Existing spatial decoder
```

This design is a recommendation and has not yet been trained or benchmarked.

Alternatively, the temporal module may operate after the existing decoder projection. This requires an agreed decoder interface modification to avoid applying the projection twice.

## 13. Optical Flow Alignment

Optical flow must be consistent with the spatial feature coordinate system.

When resizing a flow field from image resolution to feature resolution:

- Resize the horizontal and vertical flow maps.
- Scale horizontal displacement according to the width ratio.
- Scale vertical displacement according to the height ratio.
- Maintain a consistent forward or backward flow convention.
- Match the coordinate normalization convention used by the warping operation.

For a flow field at 192 × 256 resized to 6 × 8, the displacement scale is approximately 1/32 in both dimensions when using conventional pixel-unit resizing.

Validate the implementation using synthetic translations before training.

## 14. Temporal Training Strategy

Recommended initial strategy:

1. Load the trained spatial weights.
2. Freeze the spatial encoder and decoder.
3. Train the newly initialized temporal components.
4. Evaluate temporal stability and saliency prediction quality.
5. Gradually unfreeze spatial components if joint fine-tuning is required.
6. Use smaller learning rates for pretrained spatial parameters.

Example parameter freezing:

```python
for parameter in model.encoder.parameters():
    parameter.requires_grad = False

for parameter in model.decoder.parameters():
    parameter.requires_grad = False

model.encoder.eval()
model.decoder.eval()
```

During temporal training, frozen modules containing batch normalization should remain in evaluation mode.

Do not wrap the decoder forward pass in `torch.no_grad()` or `torch.inference_mode()` when gradients must propagate through the decoder into the temporal module.

If the parent model is switched to training mode, explicitly restore evaluation mode for frozen spatial modules.

## 15. Temporal State Management

The temporal implementation should support:

- Hidden-state initialization for the first frame.
- Hidden-state propagation across consecutive frames.
- State reset at video boundaries.
- State reset following detected scene cuts.
- Appropriate hidden-state detachment during truncated backpropagation through time.

Frames from unrelated videos must not share hidden states.

## 16. Spatial Reference Performance

The trained spatial model provides the following reference metrics on 5,000 SALICON validation images:

| Metric | Value |
|---|---:|
| CC | 0.850932 |
| SIM | 0.750179 |
| KL | 0.268788 |
| MSE | 0.011744 |
| NSS | 1.765434 |
| Fixation AUC | 0.859321 |
| sAUC | 0.728958 |

These are SALICON image-validation results, not DHF1K video-validation results.

For temporal improvement claims, evaluate the spatial-only and temporal models on the same video dataset using identical evaluation settings.

## 17. Computational Constraints

| Parameter | Spatial model result |
|---|---:|
| Total parameters | 1,014,449 |
| Exported FP32 weights | 4.1997 MB |
| MPS single-image latency | 8.0116 ms |
| MPS preprocessing-inclusive latency | 10.4112 ms |
| CPU preprocessing-inclusive latency | 43.0593 ms |

The final integrated model must be benchmarked independently.

The spatial benchmark does not include video decoding, optical flow, temporal processing or boundary refinement.

## 18. Integration Acceptance Checklist

- [ ] Exported weights load successfully.
- [ ] Spatial predictions match the reference model.
- [ ] Input preprocessing is consistent.
- [ ] Encoder output dimensions are correct.
- [ ] Optical flow coordinates are aligned.
- [ ] Feature warping passes synthetic translation tests.
- [ ] Temporal output is compatible with the decoder.
- [ ] Gradients propagate through the temporal module.
- [ ] Hidden states reset at video boundaries.
- [ ] Scene-cut handling is verified.
- [ ] Spatial-only and temporal models are evaluated on the same video split.
- [ ] Integrated model size and latency are measured.

## 19. Current Status

Spatial model development, SALICON training, validation evaluation, benchmarking and weight export have been completed.

Temporal integration, boundary refinement, video-level evaluation and Android deployment remain subsequent project stages.