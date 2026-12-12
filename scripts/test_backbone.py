import torch
from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)

# Select device
device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Device:", device)

# Load pretrained model
weights = MobileNet_V3_Small_Weights.DEFAULT

model = mobilenet_v3_small(weights=weights)

# Remove classification head
backbone = model.features.to(device)
backbone.eval()

# Generate a dummy RGB image
x = torch.randn(1, 3, 224, 224).to(device)

# Extract spatial features
with torch.no_grad():
    features = backbone(x)

# Count backbone parameters
params = sum(
    p.numel() for p in backbone.parameters()
)

print("Input shape:", x.shape)
print("Feature shape:", features.shape)
print("Feature device:", features.device)
print("Backbone parameters:", f"{params:,}")
print("MobileNetV3-Small test successful!")