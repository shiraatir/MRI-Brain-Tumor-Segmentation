# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Training and validation utilities for the 2D U-Net.

Validation metrics are accumulated separately for each patient volume.
This allows model performance to be summarized at the volume level,
rather than treating every 2D slice as an independent patient.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
from torch.utils.data import DataLoader


def _binary_segmentation_counts(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Calculate intersection, predicted foreground size,
    and ground-truth foreground size for every sample.
    """

    if logits.shape != targets.shape:
        raise ValueError(
            "Logits and targets must have the same shape. "
            f"Received {tuple(logits.shape)} and "
            f"{tuple(targets.shape)}."
        )

    predictions = (
        torch.sigmoid(logits) >= threshold
    )

    targets_binary = targets >= 0.5

    reduction_dimensions = tuple(
        range(1, logits.ndim)
    )

    intersection = torch.logical_and(
        predictions,
        targets_binary,
    ).sum(dim=reduction_dimensions)

    predicted_size = predictions.sum(
        dim=reduction_dimensions
    )

    target_size = targets_binary.sum(
        dim=reduction_dimensions
    )

    return (
        intersection,
        predicted_size,
        target_size,
    )


def _dice_from_counts(
    intersection: float,
    predicted_size: float,
    target_size: float,
) -> float:
    """Calculate Dice from accumulated binary counts."""

    denominator = (
        predicted_size + target_size
    )

    if denominator == 0:
        return 1.0

    return float(
        2.0 * intersection / denominator
    )


def _iou_from_counts(
    intersection: float,
    predicted_size: float,
    target_size: float,
) -> float:
    """Calculate IoU from accumulated binary counts."""

    union = (
        predicted_size
        + target_size
        - intersection
    )

    if union == 0:
        return 1.0

    return float(
        intersection / union
    )


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_function: torch.nn.Module,
    device: torch.device,
    prediction_threshold: float = 0.5,
    maximum_gradient_norm: float | None = None,
    max_batches: int | None = None,
) -> dict[str, float]:
    """
    Train the model for one epoch.

    max_batches may be used for short smoke tests.
    """

    model.train()

    total_loss = 0.0
    total_samples = 0

    total_intersection = 0.0
    total_predicted_size = 0.0
    total_target_size = 0.0

    for batch_index, batch in enumerate(
        data_loader,
        start=1,
    ):
        if (
            max_batches is not None
            and batch_index > max_batches
        ):
            break

        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        masks = batch["mask"].to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(images)

        loss = loss_function(
            logits,
            masks,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "A non-finite training loss was detected."
            )

        loss.backward()

        if maximum_gradient_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=maximum_gradient_norm,
            )

        optimizer.step()

        batch_size = images.shape[0]

        total_loss += (
            float(loss.item()) * batch_size
        )

        total_samples += batch_size

        with torch.no_grad():
            (
                intersection,
                predicted_size,
                target_size,
            ) = _binary_segmentation_counts(
                logits=logits,
                targets=masks,
                threshold=prediction_threshold,
            )

        total_intersection += float(
            intersection.sum().item()
        )

        total_predicted_size += float(
            predicted_size.sum().item()
        )

        total_target_size += float(
            target_size.sum().item()
        )

    if total_samples == 0:
        raise RuntimeError(
            "The training DataLoader produced no samples."
        )

    return {
        "loss": total_loss / total_samples,
        "dice": _dice_from_counts(
            intersection=total_intersection,
            predicted_size=total_predicted_size,
            target_size=total_target_size,
        ),
        "iou": _iou_from_counts(
            intersection=total_intersection,
            predicted_size=total_predicted_size,
            target_size=total_target_size,
        ),
        "number_of_samples": float(
            total_samples
        ),
    }


def validate_one_epoch(
    model: torch.nn.Module,
    data_loader: DataLoader,
    loss_function: torch.nn.Module,
    device: torch.device,
    prediction_threshold: float = 0.5,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """
    Validate the model without updating its parameters.

    Dice and IoU are calculated separately for each patient volume.
    The returned primary metrics are the means across volumes.
    """

    model.eval()

    total_loss = 0.0
    total_samples = 0

    volume_counts: dict[
        int,
        dict[str, float],
    ] = defaultdict(
        lambda: {
            "intersection": 0.0,
            "predicted_size": 0.0,
            "target_size": 0.0,
        }
    )

    with torch.no_grad():
        for batch_index, batch in enumerate(
            data_loader,
            start=1,
        ):
            if (
                max_batches is not None
                and batch_index > max_batches
            ):
                break

            images = batch["image"].to(
                device,
                non_blocking=True,
            )

            masks = batch["mask"].to(
                device,
                non_blocking=True,
            )

            logits = model(images)

            loss = loss_function(
                logits,
                masks,
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "A non-finite validation loss "
                    "was detected."
                )

            batch_size = images.shape[0]

            total_loss += (
                float(loss.item()) * batch_size
            )

            total_samples += batch_size

            (
                intersections,
                predicted_sizes,
                target_sizes,
            ) = _binary_segmentation_counts(
                logits=logits,
                targets=masks,
                threshold=prediction_threshold,
            )

            volume_ids = (
                batch["volume_id"]
                .detach()
                .cpu()
                .tolist()
            )

            intersections = (
                intersections
                .detach()
                .cpu()
                .tolist()
            )

            predicted_sizes = (
                predicted_sizes
                .detach()
                .cpu()
                .tolist()
            )

            target_sizes = (
                target_sizes
                .detach()
                .cpu()
                .tolist()
            )

            for (
                volume_id,
                intersection,
                predicted_size,
                target_size,
            ) in zip(
                volume_ids,
                intersections,
                predicted_sizes,
                target_sizes,
            ):
                counts = volume_counts[
                    int(volume_id)
                ]

                counts["intersection"] += float(
                    intersection
                )

                counts["predicted_size"] += float(
                    predicted_size
                )

                counts["target_size"] += float(
                    target_size
                )

    if total_samples == 0:
        raise RuntimeError(
            "The validation DataLoader produced "
            "no samples."
        )

    volume_results = []

    for volume_id, counts in sorted(
        volume_counts.items()
    ):
        dice = _dice_from_counts(
            intersection=counts["intersection"],
            predicted_size=counts[
                "predicted_size"
            ],
            target_size=counts["target_size"],
        )

        iou = _iou_from_counts(
            intersection=counts["intersection"],
            predicted_size=counts[
                "predicted_size"
            ],
            target_size=counts["target_size"],
        )

        volume_results.append(
            {
                "volume_id": volume_id,
                "dice": dice,
                "iou": iou,
                "intersection": counts[
                    "intersection"
                ],
                "predicted_size": counts[
                    "predicted_size"
                ],
                "target_size": counts[
                    "target_size"
                ],
            }
        )

    mean_volume_dice = sum(
        result["dice"]
        for result in volume_results
    ) / len(volume_results)

    mean_volume_iou = sum(
        result["iou"]
        for result in volume_results
    ) / len(volume_results)

    return {
        "loss": total_loss / total_samples,
        "mean_volume_dice": (
            mean_volume_dice
        ),
        "mean_volume_iou": (
            mean_volume_iou
        ),
        "number_of_samples": float(
            total_samples
        ),
        "number_of_volumes": len(
            volume_results
        ),
        "volume_results": volume_results,
    }