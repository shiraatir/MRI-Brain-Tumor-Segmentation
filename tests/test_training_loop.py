# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Smoke test for the complete training and validation loops.
"""

import torch
from torch.utils.data import DataLoader

from src.data_loading import get_split_files
from src.dataset import BraTSSliceDataset
from src.losses import CombinedBCEDiceLoss
from src.training import (
    train_one_epoch,
    validate_one_epoch,
)
from src.unet import UNet2D


def main() -> None:
    torch.manual_seed(42)

    device = torch.device("cpu")

    # Use only a few tumor-containing slices for this
    # technical smoke test.
    train_files = get_split_files(
        split="train",
        tumor_only=True,
    )[:4]

    validation_files = get_split_files(
        split="validation",
        tumor_only=True,
    )[:4]

    train_dataset = BraTSSliceDataset(
        split="train",
        file_paths=train_files,
    )

    validation_dataset = BraTSSliceDataset(
        split="validation",
        file_paths=validation_files,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    model = UNet2D(
        in_channels=4,
        out_channels=1,
        base_channels=8,
    ).to(device)

    loss_function = CombinedBCEDiceLoss(
        bce_weight=1.0,
        dice_weight=1.0,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    first_parameter = next(
        model.parameters()
    )

    parameter_before = (
        first_parameter
        .detach()
        .clone()
    )

    training_results = train_one_epoch(
        model=model,
        data_loader=train_loader,
        optimizer=optimizer,
        loss_function=loss_function,
        device=device,
        maximum_gradient_norm=1.0,
    )

    parameter_after = (
        first_parameter
        .detach()
        .clone()
    )

    validation_results = validate_one_epoch(
        model=model,
        data_loader=validation_loader,
        loss_function=loss_function,
        device=device,
    )

    print("Training results")
    print("----------------")
    print(training_results)

    print()
    print("Validation results")
    print("------------------")
    print(
        "Loss:",
        validation_results["loss"],
    )
    print(
        "Mean volume Dice:",
        validation_results[
            "mean_volume_dice"
        ],
    )
    print(
        "Mean volume IoU:",
        validation_results[
            "mean_volume_iou"
        ],
    )
    print(
        "Number of volumes:",
        validation_results[
            "number_of_volumes"
        ],
    )

    parameter_change = (
        parameter_after
        - parameter_before
    ).abs().sum()

    assert parameter_change > 0

    assert torch.isfinite(
        torch.tensor(
            training_results["loss"]
        )
    )

    assert torch.isfinite(
        torch.tensor(
            validation_results["loss"]
        )
    )

    assert (
        0.0
        <= training_results["dice"]
        <= 1.0
    )

    assert (
        0.0
        <= validation_results[
            "mean_volume_dice"
        ]
        <= 1.0
    )

    assert (
        0.0
        <= validation_results[
            "mean_volume_iou"
        ]
        <= 1.0
    )

    print()
    print(
        "Training-loop smoke test passed."
    )


if __name__ == "__main__":
    main()