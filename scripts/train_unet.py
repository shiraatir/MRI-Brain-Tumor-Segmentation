# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Train the 2D U-Net for binary whole-tumor segmentation.

The script:
1. Loads all training and validation slices.
2. Trains the model for several epochs.
3. Evaluates Dice and IoU at the patient-volume level.
4. Saves the model with the best validation Dice.
5. Saves an updated CSV training log after every epoch.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset import BraTSSliceDataset
from src.losses import CombinedBCEDiceLoss
from src.training import (
    train_one_epoch,
    validate_one_epoch,
)
from src.unet import UNet2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINTS_DIR = (
    PROJECT_ROOT / "results" / "checkpoints"
)

LOGS_DIR = (
    PROJECT_ROOT / "results" / "logs"
)


def parse_arguments() -> argparse.Namespace:
    """Read training parameters from the command line."""

    parser = argparse.ArgumentParser(
        description="Train the 2D U-Net."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--base-channels",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--prediction-threshold",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--maximum-gradient-norm",
        type=float,
        default=1.0,
    )

    # These options are only for short technical tests.
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-validation-batches",
        type=int,
        default=None,
    )

    return parser.parse_args()


def set_random_seed(seed: int) -> None:
    """Set the random seed for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(
    requested_device: str,
) -> torch.device:
    """Select CPU or CUDA according to availability."""

    if requested_device == "cpu":
        return torch.device("cpu")

    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but no GPU is "
                "available in the current session."
            )

        return torch.device("cuda")

    # Automatic selection.
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def save_checkpoint(
    output_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    validation_dice: float,
    arguments: argparse.Namespace,
) -> None:
    """Save model and optimizer states."""

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": (
            model.state_dict()
        ),
        "optimizer_state_dict": (
            optimizer.state_dict()
        ),
        "validation_dice": (
            validation_dice
        ),
        "training_arguments": vars(
            arguments
        ),
    }

    torch.save(
        checkpoint,
        output_path,
    )


def main() -> None:
    arguments = parse_arguments()

    if arguments.epochs <= 0:
        raise ValueError(
            "epochs must be positive."
        )

    if arguments.batch_size <= 0:
        raise ValueError(
            "batch-size must be positive."
        )

    set_random_seed(
        arguments.seed
    )

    device = select_device(
        arguments.device
    )

    CHECKPOINTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    LOGS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Training configuration")
    print("----------------------")
    print("Device:", device)
    print("Epochs:", arguments.epochs)
    print(
        "Batch size:",
        arguments.batch_size,
    )
    print(
        "Learning rate:",
        arguments.learning_rate,
    )
    print(
        "Base channels:",
        arguments.base_channels,
    )
    print(
        "Number of workers:",
        arguments.num_workers,
    )

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    train_dataset = BraTSSliceDataset(
        split="train",
        tumor_only=False,
    )

    validation_dataset = BraTSSliceDataset(
        split="validation",
        tumor_only=False,
    )

    generator = torch.Generator()
    generator.manual_seed(
        arguments.seed
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=arguments.batch_size,
        shuffle=True,
        num_workers=arguments.num_workers,
        pin_memory=(device.type == "cuda"),
        generator=generator,
        persistent_workers=(
            arguments.num_workers > 0
        ),
    )

    validation_loader = DataLoader(
        dataset=validation_dataset,
        batch_size=arguments.batch_size,
        shuffle=False,
        num_workers=arguments.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(
            arguments.num_workers > 0
        ),
    )

    print()
    print("Dataset sizes")
    print("-------------")
    print(
        "Train slices:",
        len(train_dataset),
    )
    print(
        "Validation slices:",
        len(validation_dataset),
    )
    print(
        "Train batches:",
        len(train_loader),
    )
    print(
        "Validation batches:",
        len(validation_loader),
    )

    model = UNet2D(
        in_channels=4,
        out_channels=1,
        base_channels=(
            arguments.base_channels
        ),
    ).to(device)

    loss_function = CombinedBCEDiceLoss(
        bce_weight=1.0,
        dice_weight=1.0,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=arguments.learning_rate,
    )

    number_of_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print()
    print(
        "Trainable parameters:",
        f"{number_of_parameters:,}",
    )

    best_validation_dice = -1.0
    best_epoch = None
    history = []

    history_path = (
        LOGS_DIR
        / "unet_training_history.csv"
    )

    best_checkpoint_path = (
        CHECKPOINTS_DIR
        / "best_unet.pt"
    )

    last_checkpoint_path = (
        CHECKPOINTS_DIR
        / "last_unet.pt"
    )

    best_volume_results_path = (
        LOGS_DIR
        / "best_validation_volume_results.csv"
    )

    print()
    print("Starting training")
    print("=================")

    for epoch in range(
        1,
        arguments.epochs + 1,
    ):
        epoch_start_time = time.time()

        training_results = train_one_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            loss_function=loss_function,
            device=device,
            prediction_threshold=(
                arguments.prediction_threshold
            ),
            maximum_gradient_norm=(
                arguments.maximum_gradient_norm
            ),
            max_batches=(
                arguments.max_train_batches
            ),
        )

        validation_results = validate_one_epoch(
            model=model,
            data_loader=validation_loader,
            loss_function=loss_function,
            device=device,
            prediction_threshold=(
                arguments.prediction_threshold
            ),
            max_batches=(
                arguments.max_validation_batches
            ),
        )

        epoch_duration = (
            time.time() - epoch_start_time
        )

        validation_dice = validation_results[
            "mean_volume_dice"
        ]

        history_row = {
            "epoch": epoch,
            "train_loss": (
                training_results["loss"]
            ),
            "train_dice": (
                training_results["dice"]
            ),
            "train_iou": (
                training_results["iou"]
            ),
            "validation_loss": (
                validation_results["loss"]
            ),
            "validation_mean_volume_dice": (
                validation_dice
            ),
            "validation_mean_volume_iou": (
                validation_results[
                    "mean_volume_iou"
                ]
            ),
            "epoch_seconds": epoch_duration,
        }

        history.append(
            history_row
        )

        # Rewrite the history after every epoch,
        # so partial progress is preserved.
        pd.DataFrame(history).to_csv(
            history_path,
            index=False,
        )

        save_checkpoint(
            output_path=last_checkpoint_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            validation_dice=validation_dice,
            arguments=arguments,
        )

        improved = (
            validation_dice
            > best_validation_dice
        )

        if improved:
            best_validation_dice = (
                validation_dice
            )
            best_epoch = epoch

            save_checkpoint(
                output_path=best_checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                validation_dice=(
                    validation_dice
                ),
                arguments=arguments,
            )

            pd.DataFrame(
                validation_results[
                    "volume_results"
                ]
            ).to_csv(
                best_volume_results_path,
                index=False,
            )

        print()
        print(
            f"Epoch {epoch}/"
            f"{arguments.epochs}"
        )
        print("-" * 28)
        print(
            "Train loss:",
            f"{training_results['loss']:.4f}",
        )
        print(
            "Train Dice:",
            f"{training_results['dice']:.4f}",
        )
        print(
            "Validation loss:",
            f"{validation_results['loss']:.4f}",
        )
        print(
            "Validation volume Dice:",
            f"{validation_dice:.4f}",
        )
        print(
            "Validation volume IoU:",
            f"{validation_results['mean_volume_iou']:.4f}",
        )
        print(
            "Validation volumes:",
            validation_results[
                "number_of_volumes"
            ],
        )
        print(
            "Epoch time:",
            f"{epoch_duration:.1f} seconds",
        )

        if improved:
            print(
                "New best model saved."
            )

    print()
    print("Training completed")
    print("==================")
    print("Best epoch:", best_epoch)
    print(
        "Best validation Dice:",
        f"{best_validation_dice:.4f}",
    )
    print(
        "Best checkpoint:",
        best_checkpoint_path,
    )
    print(
        "Training history:",
        history_path,
    )


if __name__ == "__main__":
    main()