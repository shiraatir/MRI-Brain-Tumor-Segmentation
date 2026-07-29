# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Tune the probability threshold of the best U-Net checkpoint.

The model is evaluated on the complete validation set.
Predictions are accumulated at the patient-volume level.

The test set is not used.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset import BraTSSliceDataset
from src.unet import UNet2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "checkpoints"
    / "best_unet.pt"
)

TABLES_DIR = (
    PROJECT_ROOT
    / "results"
    / "tables"
)


def dice_from_counts(
    intersection: float,
    predicted_size: float,
    target_size: float,
) -> float:
    """Calculate Dice from accumulated volume counts."""

    denominator = predicted_size + target_size

    if denominator == 0:
        return 1.0

    return float(
        2.0 * intersection / denominator
    )


def iou_from_counts(
    intersection: float,
    predicted_size: float,
    target_size: float,
) -> float:
    """Calculate IoU from accumulated volume counts."""

    union = (
        predicted_size
        + target_size
        - intersection
    )

    if union == 0:
        return 1.0

    return float(intersection / union)


def load_best_model(
    device: torch.device,
) -> tuple[UNet2D, dict]:
    """Load the best trained checkpoint."""

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
    )

    training_arguments = checkpoint.get(
        "training_arguments",
        {},
    )

    base_channels = int(
        training_arguments.get(
            "base_channels",
            16,
        )
    )

    model = UNet2D(
        in_channels=4,
        out_channels=1,
        base_channels=base_channels,
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint


def main() -> None:
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    model, checkpoint = load_best_model(
        device=device
    )

    # 0.10, 0.15, ..., 0.90
    thresholds = np.round(
        np.arange(0.10, 0.91, 0.05),
        decimals=2,
    ).tolist()

    validation_dataset = BraTSSliceDataset(
        split="validation",
        tumor_only=False,
    )

    number_of_workers = (
        4 if device.type == "cuda" else 0
    )

    validation_loader = DataLoader(
        dataset=validation_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=number_of_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(
            number_of_workers > 0
        ),
    )

    # counts[threshold][volume_id]
    counts = {
        threshold: defaultdict(
            lambda: {
                "intersection": 0.0,
                "predicted_size": 0.0,
                "target_size": 0.0,
            }
        )
        for threshold in thresholds
    }

    print(
        "Validation slices:",
        len(validation_dataset),
    )
    print(
        "Thresholds:",
        thresholds,
    )
    print()
    print("Running validation inference...")

    with torch.inference_mode():
        for batch_index, batch in enumerate(
            validation_loader,
            start=1,
        ):
            images = batch["image"].to(
                device,
                non_blocking=True,
            )

            targets = (
                batch["mask"].to(
                    device,
                    non_blocking=True,
                )
                >= 0.5
            )

            logits = model(images)

            probabilities = torch.sigmoid(
                logits
            )

            volume_ids = (
                batch["volume_id"]
                .detach()
                .cpu()
                .tolist()
            )

            target_sizes = (
                targets.sum(dim=(1, 2, 3))
                .detach()
                .cpu()
                .tolist()
            )

            for threshold in thresholds:
                predictions = (
                    probabilities >= threshold
                )

                intersections = (
                    torch.logical_and(
                        predictions,
                        targets,
                    )
                    .sum(dim=(1, 2, 3))
                    .detach()
                    .cpu()
                    .tolist()
                )

                predicted_sizes = (
                    predictions
                    .sum(dim=(1, 2, 3))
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
                    volume_counts = counts[
                        threshold
                    ][int(volume_id)]

                    volume_counts[
                        "intersection"
                    ] += float(intersection)

                    volume_counts[
                        "predicted_size"
                    ] += float(predicted_size)

                    volume_counts[
                        "target_size"
                    ] += float(target_size)

            if batch_index % 100 == 0:
                print(
                    f"Processed batch "
                    f"{batch_index}/"
                    f"{len(validation_loader)}"
                )

    detailed_rows = []

    for threshold in thresholds:
        for volume_id, volume_counts in sorted(
            counts[threshold].items()
        ):
            intersection = volume_counts[
                "intersection"
            ]

            predicted_size = volume_counts[
                "predicted_size"
            ]

            target_size = volume_counts[
                "target_size"
            ]

            detailed_rows.append(
                {
                    "threshold": threshold,
                    "volume_id": volume_id,
                    "dice": dice_from_counts(
                        intersection=intersection,
                        predicted_size=predicted_size,
                        target_size=target_size,
                    ),
                    "iou": iou_from_counts(
                        intersection=intersection,
                        predicted_size=predicted_size,
                        target_size=target_size,
                    ),
                    "intersection": intersection,
                    "predicted_voxels": (
                        predicted_size
                    ),
                    "ground_truth_voxels": (
                        target_size
                    ),
                }
            )

    detailed_table = pd.DataFrame(
        detailed_rows
    )

    summary_table = (
        detailed_table
        .groupby(
            "threshold",
            as_index=False,
        )
        .agg(
            mean_dice=("dice", "mean"),
            median_dice=("dice", "median"),
            std_dice=("dice", "std"),
            mean_iou=("iou", "mean"),
            median_iou=("iou", "median"),
            std_iou=("iou", "std"),
        )
        .sort_values(
            [
                "mean_dice",
                "mean_iou",
            ],
            ascending=False,
        )
    )

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    details_path = (
        TABLES_DIR
        / "unet_threshold_validation_details.csv"
    )

    summary_path = (
        TABLES_DIR
        / "unet_threshold_validation_summary.csv"
    )

    selected_configuration_path = (
        TABLES_DIR
        / "selected_unet_configuration.json"
    )

    detailed_table.to_csv(
        details_path,
        index=False,
    )

    summary_table.to_csv(
        summary_path,
        index=False,
    )

    best_row = summary_table.iloc[0]

    selected_configuration = {
        "checkpoint": str(CHECKPOINT_PATH.relative_to(PROJECT_ROOT)),
        "checkpoint_epoch": int(
            checkpoint["epoch"]
        ),
        "probability_threshold": float(
            best_row["threshold"]
        ),
        "validation_mean_dice": float(
            best_row["mean_dice"]
        ),
        "validation_mean_iou": float(
            best_row["mean_iou"]
        ),
        "base_channels": int(
            checkpoint["training_arguments"][
                "base_channels"
            ]
        ),
    }

    with open(
        selected_configuration_path,
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            selected_configuration,
            output_file,
            indent=4,
        )

    print()
    print("Validation threshold summary")
    print("----------------------------")
    print(
        summary_table.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    print()
    print(
        "Selected threshold:",
        selected_configuration[
            "probability_threshold"
        ],
    )
    print(
        "Mean validation Dice:",
        f"{selected_configuration['validation_mean_dice']:.4f}",
    )
    print(
        "Mean validation IoU:",
        f"{selected_configuration['validation_mean_iou']:.4f}",
    )
    print()
    print("Saved:")
    print(details_path)
    print(summary_path)
    print(selected_configuration_path)


if __name__ == "__main__":
    main()