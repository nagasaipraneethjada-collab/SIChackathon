
import torch
import torch.nn.functional as F


@torch.no_grad()
def segmentation_metrics(prediction, target, valid=None):

    if valid is None:
        valid = torch.ones_like(target)

    valid = valid.bool()

    if not valid.any():
        raise ValueError("No valid pixels")

    prediction = prediction[valid]
    target = target[valid]

    # Mean Absolute Error
    mae = (prediction - target).abs().mean()

    # Convert probabilities into binary masks
    pred = prediction >= 0.5
    gt = target >= 0.5

    intersection = (pred & gt).sum().float()
    union = (pred | gt).sum().float()

    pred_count = pred.sum().float()
    gt_count = gt.sum().float()

    # Intersection over Union
    iou = (
        intersection / union
        if union > 0
        else torch.tensor(1.0)
    )

    # Dice score
    denominator = pred_count + gt_count

    dice = (
        2 * intersection / denominator
        if denominator > 0
        else torch.tensor(1.0)
    )

    return {
        "MAE": mae.item(),
        "IoU": iou.item(),
        "Dice": dice.item()
    }


@torch.no_grad()
def boundary_metrics(
    prediction,
    target,
    valid=None,
    tolerance=2
):

    if valid is None:
        valid = torch.ones_like(target)

    valid = valid.bool()

    if not valid.any():
        raise ValueError("No valid pixels")

    pred = ((prediction >= 0.5) & valid).float()
    gt = ((target >= 0.5) & valid).float()

    kernel = 2 * tolerance + 1

    # Allow small boundary location differences
    pred_dilated = F.max_pool2d(
        pred,
        kernel_size=kernel,
        stride=1,
        padding=tolerance
    )

    gt_dilated = F.max_pool2d(
        gt,
        kernel_size=kernel,
        stride=1,
        padding=tolerance
    )

    pred_count = pred.sum().item()
    gt_count = gt.sum().item()

    if pred_count == 0 and gt_count == 0:
        precision = recall = fscore = 1.0

    elif pred_count == 0 or gt_count == 0:
        precision = recall = fscore = 0.0

    else:

        precision = (
            (pred * gt_dilated).sum().item()
            / pred_count
        )

        recall = (
            (gt * pred_dilated).sum().item()
            / gt_count
        )

        fscore = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

    return {
        "Boundary_Precision": precision,
        "Boundary_Recall": recall,
        "Boundary_Fscore": fscore
    }


# Independent metric testing
if __name__ == "__main__":

    mask = torch.zeros(1, 1, 224, 224)

    mask[:, :, 60:160, 60:160] = 1.0

    boundary = torch.zeros_like(mask)

    boundary[:, :, 60:160, 60:160] = 1.0

    boundary[:, :, 62:158, 62:158] = 0.0

    valid = torch.ones_like(mask)

    print("\nEvaluation Metrics Test")
    print("-" * 40)

    print("\nPerfect segmentation:")

    perfect = segmentation_metrics(
        mask, mask, valid
    )

    for name, value in perfect.items():
        print(f"{name}: {value:.6f}")

    print("\nPerfect boundary:")

    perfect_boundary = boundary_metrics(
        boundary, boundary, valid
    )

    for name, value in perfect_boundary.items():
        print(f"{name}: {value:.6f}")

    print("\nShifted segmentation:")

    shifted_mask = torch.roll(
        mask, shifts=5, dims=3
    )

    shifted = segmentation_metrics(
        shifted_mask, mask, valid
    )

    for name, value in shifted.items():
        print(f"{name}: {value:.6f}")

    print("\nShifted boundary:")

    shifted_boundary = torch.roll(
        boundary, shifts=5, dims=3
    )

    shifted_edges = boundary_metrics(
        shifted_boundary, boundary, valid
    )

    for name, value in shifted_edges.items():
        print(f"{name}: {value:.6f}")

    assert perfect["MAE"] == 0.0
    assert perfect["IoU"] == 1.0
    assert perfect["Dice"] == 1.0

    assert perfect_boundary["Boundary_Fscore"] == 1.0

    assert shifted["IoU"] < 1.0

    assert shifted_edges["Boundary_Fscore"] < 1.0

    print("\nAll evaluation metrics working successfully!")
