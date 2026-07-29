# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Tests for the binary segmentation loss functions.
"""

import torch

from src.losses import (
    CombinedBCEDiceLoss,
    DiceLoss,
    soft_dice_score,
)


def main() -> None:
    torch.manual_seed(42)

    targets = torch.zeros(
        2,
        1,
        32,
        32,
        dtype=torch.float32,
    )

    # Add artificial tumor regions.
    targets[0, 0, 8:16, 10:20] = 1.0
    targets[1, 0, 15:25, 12:22] = 1.0

    # Near-perfect logits:
    # large positive values for tumor,
    # large negative values for background.
    perfect_logits = torch.where(
        targets == 1,
        torch.tensor(10.0),
        torch.tensor(-10.0),
    )

    perfect_dice = soft_dice_score(
        logits=perfect_logits,
        targets=targets,
    )

    perfect_dice_loss = DiceLoss()(
        perfect_logits,
        targets,
    )

    print("Near-perfect prediction")
    print("-----------------------")
    print(
        "Soft Dice:",
        float(perfect_dice),
    )
    print(
        "Dice loss:",
        float(perfect_dice_loss),
    )

    assert perfect_dice > 0.99
    assert perfect_dice_loss < 0.01

    # Completely incorrect logits.
    incorrect_logits = -perfect_logits

    incorrect_dice = soft_dice_score(
        logits=incorrect_logits,
        targets=targets,
    )

    print()
    print("Incorrect prediction")
    print("--------------------")
    print(
        "Soft Dice:",
        float(incorrect_dice),
    )

    assert incorrect_dice < 0.01

    # Test the combined loss and its gradient.
    random_logits = torch.randn(
        2,
        1,
        32,
        32,
        requires_grad=True,
    )

    loss_function = CombinedBCEDiceLoss(
        bce_weight=1.0,
        dice_weight=1.0,
    )

    total_loss = loss_function(
        random_logits,
        targets,
    )

    print()
    print("Combined loss")
    print("-------------")
    print(
        "BCE + Dice loss:",
        float(total_loss),
    )

    assert total_loss.ndim == 0
    assert torch.isfinite(total_loss)
    assert total_loss > 0

    total_loss.backward()

    assert random_logits.grad is not None
    assert torch.isfinite(
        random_logits.grad
    ).all()

    print(
        "Gradient minimum:",
        float(random_logits.grad.min()),
    )
    print(
        "Gradient maximum:",
        float(random_logits.grad.max()),
    )

    # Test an empty ground-truth mask.
    empty_targets = torch.zeros(
        1,
        1,
        32,
        32,
    )

    empty_logits = torch.full(
        size=(1, 1, 32, 32),
        fill_value=-10.0,
    )

    empty_dice = soft_dice_score(
        logits=empty_logits,
        targets=empty_targets,
    )

    print()
    print("Empty target and empty prediction")
    print("---------------------------------")
    print(
        "Soft Dice:",
        float(empty_dice),
    )

    assert torch.isfinite(empty_dice)

    print()
    print("Loss-function tests passed.")


if __name__ == "__main__":
    main()