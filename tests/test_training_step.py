# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Smoke test for one complete U-Net training step using real MRI data.

The test verifies:
1. Loading a real batch of tumor-containing MRI slices.
2. Forward propagation through the U-Net.
3. Calculation of the combined BCE and Dice loss.
4. Backpropagation.
5. Updating the model parameters with Adam.
"""

import torch
from torch.utils.data import DataLoader

from src.dataset import BraTSSliceDataset
from src.losses import CombinedBCEDiceLoss
from src.unet import UNet2D


def main() -> None:
    torch.manual_seed(42)

    device = torch.device("cpu")

    print("Device:", device)

    # Tumor-only sampling is used here only to ensure that the
    # smoke-test batch contains foreground pixels.
    train_dataset = BraTSSliceDataset(
        split="train",
        tumor_only=True,
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    batch = next(iter(train_loader))

    images = batch["image"].to(device)
    masks = batch["mask"].to(device)

    print()
    print("Real MRI batch")
    print("--------------")
    print("Image shape:", tuple(images.shape))
    print("Mask shape:", tuple(masks.shape))
    print("Tumor pixels:", int(masks.sum().item()))
    print("Volume IDs:", batch["volume_id"].tolist())
    print("Slice IDs:", batch["slice_id"].tolist())

    assert images.shape == (
        2,
        4,
        240,
        240,
    )

    assert masks.shape == (
        2,
        1,
        240,
        240,
    )

    assert masks.sum() > 0

    model = UNet2D(
        in_channels=4,
        out_channels=1,
        base_channels=16,
    ).to(device)

    loss_function = CombinedBCEDiceLoss(
        bce_weight=1.0,
        dice_weight=1.0,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    model.train()

    # Save one parameter tensor before the optimizer step.
    first_parameter = next(
        model.parameters()
    )

    parameter_before = (
        first_parameter
        .detach()
        .clone()
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    logits = model(images)

    loss = loss_function(
        logits,
        masks,
    )

    print()
    print("Forward pass")
    print("------------")
    print("Logits shape:", tuple(logits.shape))
    print("Training loss:", float(loss.item()))
    print(
        "Logits minimum:",
        float(logits.min().item()),
    )
    print(
        "Logits maximum:",
        float(logits.max().item()),
    )

    assert logits.shape == masks.shape
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)

    loss.backward()

    gradient_norm = torch.sqrt(
        sum(
            parameter.grad.detach().pow(2).sum()
            for parameter in model.parameters()
            if parameter.grad is not None
        )
    )

    print()
    print("Backward pass")
    print("-------------")
    print(
        "Global gradient norm:",
        float(gradient_norm.item()),
    )

    assert torch.isfinite(gradient_norm)
    assert gradient_norm > 0

    optimizer.step()

    parameter_after = (
        first_parameter
        .detach()
        .clone()
    )

    parameter_change = (
        parameter_after
        - parameter_before
    ).abs().sum()

    print()
    print("Optimizer step")
    print("--------------")
    print(
        "Absolute parameter change:",
        float(parameter_change.item()),
    )

    assert parameter_change > 0

    probabilities = torch.sigmoid(
        logits.detach()
    )

    predictions = (
        probabilities >= 0.5
    ).float()

    print(
        "Predicted foreground pixels:",
        int(predictions.sum().item()),
    )

    print()
    print(
        "Real-data training-step test passed."
    )


if __name__ == "__main__":
    main()