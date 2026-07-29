# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Loss functions for binary whole-tumor segmentation.

The model returns logits without applying sigmoid.
BCEWithLogitsLoss applies sigmoid internally, while the Dice loss
converts the logits to probabilities explicitly.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def soft_dice_score(
    logits: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1.0,
) -> torch.Tensor:
    """
    Calculate the differentiable Dice score.

    Parameters
    ----------
    logits:
        Raw model outputs with shape (B, 1, H, W).

    targets:
        Binary ground-truth masks with shape (B, 1, H, W).

    smooth:
        Small stabilizing value that prevents division by zero.

    Returns
    -------
    torch.Tensor:
        Mean soft Dice score across the batch.
    """

    if logits.shape != targets.shape:
        raise ValueError(
            "Logits and targets must have the same shape. "
            f"Received {tuple(logits.shape)} and "
            f"{tuple(targets.shape)}."
        )

    if logits.ndim != 4:
        raise ValueError(
            "Expected tensors with shape (B, C, H, W), "
            f"but received {tuple(logits.shape)}."
        )

    probabilities = torch.sigmoid(logits)
    targets = targets.float()

    # Flatten each sample independently.
    probabilities = probabilities.flatten(
        start_dim=1
    )

    targets = targets.flatten(
        start_dim=1
    )

    intersection = (
        probabilities * targets
    ).sum(dim=1)

    denominator = (
        probabilities.sum(dim=1)
        + targets.sum(dim=1)
    )

    dice_per_sample = (
        (2.0 * intersection + smooth)
        / (denominator + smooth)
    )

    return dice_per_sample.mean()


class DiceLoss(nn.Module):
    """
    Differentiable Dice loss.

    Dice loss = 1 - soft Dice score.
    """

    def __init__(
        self,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()

        if smooth <= 0:
            raise ValueError(
                "smooth must be positive."
            )

        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        dice = soft_dice_score(
            logits=logits,
            targets=targets,
            smooth=self.smooth,
        )

        return 1.0 - dice


class CombinedBCEDiceLoss(nn.Module):
    """
    Weighted combination of BCE and Dice loss.

    Total loss:
        bce_weight * BCE
        + dice_weight * DiceLoss
    """

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()

        if bce_weight < 0:
            raise ValueError(
                "bce_weight cannot be negative."
            )

        if dice_weight < 0:
            raise ValueError(
                "dice_weight cannot be negative."
            )

        if (
            bce_weight == 0
            and dice_weight == 0
        ):
            raise ValueError(
                "At least one loss weight must be positive."
            )

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

        self.bce_loss = nn.BCEWithLogitsLoss()

        self.dice_loss = DiceLoss(
            smooth=smooth
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        if logits.shape != targets.shape:
            raise ValueError(
                "Logits and targets must have the same shape. "
                f"Received {tuple(logits.shape)} and "
                f"{tuple(targets.shape)}."
            )

        bce = self.bce_loss(
            logits,
            targets.float(),
        )

        dice = self.dice_loss(
            logits,
            targets,
        )

        total_loss = (
            self.bce_weight * bce
            + self.dice_weight * dice
        )

        return total_loss