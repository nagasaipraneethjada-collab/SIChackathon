
import torch
import torch.nn as nn
import torch.nn.functional as F


# Masked Binary Cross-Entropy Loss
def masked_bce_loss(logits, target, valid):

    loss = F.binary_cross_entropy_with_logits(
        logits,
        target,
        reduction="none"
    )

    loss = loss * valid

    return loss.sum() / valid.sum().clamp_min(1.0)


# Masked Dice Loss
def masked_dice_loss(
    logits, target, valid, smooth=1.0
):

    prediction = torch.sigmoid(logits)

    prediction = prediction * valid
    target = target * valid

    dims = (1, 2, 3)

    intersection = (
        prediction * target
    ).sum(dim=dims)

    denominator = (
        prediction.sum(dim=dims)
        + target.sum(dim=dims)
    )

    dice = (
        2.0 * intersection + smooth
    ) / (
        denominator + smooth
    )

    return 1.0 - dice.mean()


# Combined Boundary Refinement Loss
class BoundaryRefinementLoss(nn.Module):

    def __init__(
        self,
        saliency_weight=1.0,
        boundary_weight=0.5
    ):

        super().__init__()

        self.saliency_weight = saliency_weight
        self.boundary_weight = boundary_weight

    def forward(self, outputs, batch):

        # Ground truth targets
        mask = batch["mask"]
        boundary = batch["boundary"]

        # Validity masks
        valid = batch["valid"]

        boundary_valid = batch["boundary_valid"]

        # Model predictions
        refined_logits = outputs["refined_logits"]

        boundary_logits = outputs["boundary_logits"]

        # Saliency loss
        saliency_bce = masked_bce_loss(
            refined_logits, mask, valid
        )

        saliency_dice = masked_dice_loss(
            refined_logits, mask, valid
        )

        saliency_loss = (
            saliency_bce + saliency_dice
        )

        # Boundary loss
        boundary_bce = masked_bce_loss(
            boundary_logits,
            boundary,
            boundary_valid
        )

        boundary_dice = masked_dice_loss(
            boundary_logits,
            boundary,
            boundary_valid
        )

        boundary_loss = (
            boundary_bce + boundary_dice
        )

        # Total combined loss
        total_loss = (
            self.saliency_weight * saliency_loss
            + self.boundary_weight * boundary_loss
        )

        return {
            "total_loss": total_loss,
            "saliency_loss": saliency_loss,
            "boundary_loss": boundary_loss,
            "saliency_bce": saliency_bce,
            "saliency_dice": saliency_dice,
            "boundary_bce": boundary_bce,
            "boundary_dice": boundary_dice
        }


# Test loss functions with the actual network
if __name__ == "__main__":

    from boundary_refinement import (
        BoundaryRefinementNet
    )

    torch.manual_seed(42)

    model = BoundaryRefinementNet()

    criterion = BoundaryRefinementLoss()

    # Simulated input tensors
    image = torch.rand(2, 3, 224, 224)

    coarse = torch.rand(2, 1, 224, 224)

    edges = torch.rand(2, 1, 224, 224)

    # Create synthetic foreground masks
    mask = torch.zeros(2, 1, 224, 224)

    mask[:, :, 60:160, 60:160] = 1.0

    # Create synthetic boundary targets
    boundary = torch.zeros_like(mask)

    boundary[:, :, 60:160, 60:160] = 1.0

    boundary[:, :, 62:158, 62:158] = 0.0

    batch = {
        "mask": mask,
        "boundary": boundary,
        "valid": torch.ones_like(mask),
        "boundary_valid": torch.ones_like(mask)
    }

    # Forward pass
    outputs = model(image, coarse, edges)

    # Calculate losses
    losses = criterion(outputs, batch)

    print("\nBoundary Refinement Loss Test")
    print("-" * 40)

    for name, value in losses.items():

        print(f"{name}: {value.item():.6f}")

        assert torch.isfinite(value).item()

    # Test backpropagation
    model.zero_grad()

    losses["total_loss"].backward()

    gradients_valid = all(
        p.grad is not None
        and torch.isfinite(p.grad).all().item()
        for p in model.parameters()
        if p.requires_grad
    )

    assert gradients_valid, "Gradient test failed"

    print("\nBackpropagation successful!")

    print("Gradients valid:", gradients_valid)

    print("All loss functions working successfully!")
