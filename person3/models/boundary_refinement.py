
import torch
import torch.nn as nn


# Lightweight convolution block
class DepthwiseSeparableConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            # Depthwise convolution
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                groups=in_channels,
                bias=False
            ),

            nn.BatchNorm2d(in_channels),

            nn.ReLU(inplace=True),

            # Pointwise convolution
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.block(x)


# Boundary Refinement Network
class BoundaryRefinementNet(nn.Module):

    def __init__(self, channels=32):

        super().__init__()

        # Input channels:
        # RGB image = 3
        # Coarse saliency = 1
        # Edge map = 1
        # Total = 5

        self.input_conv = nn.Sequential(

            nn.Conv2d(
                5,
                channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(channels),

            nn.ReLU(inplace=True)
        )

        # Lightweight feature extraction
        self.features = nn.Sequential(

            DepthwiseSeparableConv(
                channels, channels
            ),

            DepthwiseSeparableConv(
                channels, channels
            ),

            DepthwiseSeparableConv(
                channels, channels
            )
        )

        # Saliency correction head
        self.saliency_head = nn.Conv2d(
            channels, 1, kernel_size=1
        )

        # Boundary prediction head
        self.boundary_head = nn.Conv2d(
            channels, 1, kernel_size=1
        )

        # Start with minimal saliency correction
        nn.init.zeros_(self.saliency_head.weight)
        nn.init.zeros_(self.saliency_head.bias)

    def forward(self, image, coarse_saliency, edges):

        # Combine RGB, saliency and edge information
        x = torch.cat(
            [image, coarse_saliency, edges],
            dim=1
        )

        # Extract features
        x = self.input_conv(x)

        features = self.features(x) + x

        # Predict saliency correction
        correction = self.saliency_head(features)

        # Convert coarse probabilities to logits
        coarse_logits = torch.logit(
            coarse_saliency,
            eps=1e-4
        )

        # Residual saliency refinement
        refined_logits = coarse_logits + correction

        refined_saliency = torch.sigmoid(
            refined_logits
        )

        # Predict object boundaries
        boundary_logits = self.boundary_head(
            features
        )

        boundary = torch.sigmoid(
            boundary_logits
        )

        return {
            "refined_saliency": refined_saliency,
            "boundary": boundary,
            "refined_logits": refined_logits,
            "boundary_logits": boundary_logits
        }


# Test the model independently
if __name__ == "__main__":

    torch.manual_seed(42)

    device = torch.device("cpu")

    model = BoundaryRefinementNet().to(device)

    model.eval()

    # Simulated inputs
    image = torch.rand(
        4, 3, 224, 224
    ).to(device)

    coarse_saliency = torch.rand(
        4, 1, 224, 224
    ).to(device)

    edges = torch.rand(
        4, 1, 224, 224
    ).to(device)

    # Forward pass
    with torch.no_grad():

        output = model(
            image,
            coarse_saliency,
            edges
        )

    # Count model parameters
    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nBoundary Refinement Network")
    print("-" * 40)

    print("Device:", device)

    print("Input image:", image.shape)

    print(
        "Coarse saliency:",
        coarse_saliency.shape
    )

    print("Edge map:", edges.shape)

    print("\nOutput shapes:")

    for key, value in output.items():

        print(f"{key}: {value.shape}")

    print("\nRefined saliency range:")

    print(
        output["refined_saliency"].min().item(),
        output["refined_saliency"].max().item()
    )

    print("\nTotal parameters:", total_params)

    print("Trainable parameters:", trainable_params)

    print(
        "Estimated FP32 weight size:",
        round(total_params * 4 / 1024, 2),
        "KB"
    )

    # Verify outputs
    assert output["refined_saliency"].shape == (
        4, 1, 224, 224
    )

    assert output["boundary"].shape == (
        4, 1, 224, 224
    )

    assert all(
        torch.isfinite(value).all()
        for value in output.values()
    )

    print("\nBoundary Refinement Network")
    print("working successfully!")
