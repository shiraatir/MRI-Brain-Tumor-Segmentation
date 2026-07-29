# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Overfit a fixed, tiny batch of real MRI slices.

This is a diagnostic test, not a final training experiment.
A correctly implemented segmentation pipeline should be able to
reduce the loss on a fixed batch of tumor-containing slices.
"""

import torch
from torch.utils.data import DataLoader

from src.dataset import BraTSSliceDataset
from src.losses import (
    CombinedBCEDiceLoss,
    soft_dice_score,
)
from src.unet import UNet2D


def hard_dice_score(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    epsilon: float = 1e-6,
) -> float:
    """Calculate binary Dice after sigmoid and thresholding."""

    predictions = (
        torch.sigmoid(logits) >= threshold
    ).float()

    intersection = (
        predictions * targets
    ).sum()

    denominator = (
        predictions.sum()
        + targets.sum()
    )

    dice = (
        (2.0 * intersection + epsilon)
        / (denominator + epsilon)
    )

    return float(dice.item())


def main() -> None:
    torch.manual_seed(42)

    device = torch.device("cpu")
    print("Device:", device)

    dataset = BraTSSliceDataset(
        split="train",
        tumor_only=True,
    )

    generator = torch.Generator()
    generator.manual_seed(42)

    loader = DataLoader(
        dataset=dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )

    # This batch remains fixed throughout the entire test.
    batch = next(iter(loader))

    images = batch["image"].to(device)
    masks = batch["mask"].to(device)

    print("Image shape:", tuple(images.shape))
    print("Mask shape:", tuple(masks.shape))
    print("Tumor pixels:", int(masks.sum().item()))
    print("Volume IDs:", batch["volume_id"].tolist())
    print("Slice IDs:", batch["slice_id"].tolist())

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

    number_of_steps = 25
    initial_loss = None

    model.train()

    print()
    print("Step | Loss   | Soft Dice | Hard Dice")
    print("--------------------------------------")

    for step in range(1, number_of_steps + 1):
        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        loss = loss_function(
            logits,
            masks,
        )

        if initial_loss is None:
            initial_loss = float(loss.item())

        loss.backward()
        optimizer.step()

        if step == 1 or step % 5 == 0:
            with torch.no_grad():
                soft_dice = soft_dice_score(
                    logits=logits,
                    targets=masks,
                )

                hard_dice = hard_dice_score(
                    logits=logits,
                    targets=masks,
                )

            print(
                f"{step:4d} | "
                f"{loss.item():6.4f} | "
                f"{soft_dice.item():9.4f} | "
                f"{hard_dice:9.4f}"
            )

    model.eval()

    with torch.no_grad():
        final_logits = model(images)

        final_loss = loss_function(
            final_logits,
            masks,
        )

        final_soft_dice = soft_dice_score(
            logits=final_logits,
            targets=masks,
        )

        final_hard_dice = hard_dice_score(
            logits=final_logits,
            targets=masks,
        )

    print()
    print("Tiny-batch overfitting result")
    print("-----------------------------")
    print(f"Initial loss: {initial_loss:.4f}")
    print(f"Final loss:   {final_loss.item():.4f}")
    print(
        "Final soft Dice:",
        f"{final_soft_dice.item():.4f}",
    )
    print(
        "Final hard Dice:",
        f"{final_hard_dice:.4f}",
    )

    assert torch.isfinite(final_loss)

    assert final_loss.item() < initial_loss, (
        "The loss did not decrease on the fixed batch."
    )

    print()
    print("Tiny-batch overfitting test passed.")


if __name__ == "__main__":
    main()