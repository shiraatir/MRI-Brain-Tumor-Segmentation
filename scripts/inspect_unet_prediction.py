# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Visual inspection of the best trained U-Net checkpoint.

The script selects an informative validation slice, runs the
best model, calculates Dice and IoU, and saves a comparison figure.
"""

from pathlib import Path

import matplotlib
import json
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.inspect_baseline_prediction import (
    select_representative_validation_slice,
)
from src.metrics import (
    dice_score,
    iou_score,
)
from src.unet import UNet2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "checkpoints"
    / "best_unet.pt"
)

CONFIGURATION_PATH = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "selected_unet_configuration.json"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
)


def load_best_model(
    device: torch.device,
) -> tuple[UNet2D, dict]:
    """Load the best saved U-Net checkpoint."""

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: "
            f"{CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
    )

    arguments = checkpoint.get(
        "training_arguments",
        {},
    )

    base_channels = int(
        arguments.get(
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

    if not CONFIGURATION_PATH.exists():
        raise FileNotFoundError(
            f"Selected configuration not found: "
            f"{CONFIGURATION_PATH}"
            )

    with open(
        CONFIGURATION_PATH,
        "r",
        encoding="utf-8",
    ) as configuration_file:
        selected_configuration = json.load(
            configuration_file
        )

    selected_threshold = float(
        selected_configuration[
            "probability_threshold"
        ]
    )

    print(
        "Selected probability threshold:",
        selected_threshold,
    )

    model, checkpoint = load_best_model(
        device=device
    )

    sample = (
        select_representative_validation_slice()
    )

    image = sample["image"]
    ground_truth = sample["whole_tumor"]

    image_tensor = torch.from_numpy(
        np.moveaxis(
            image,
            source=-1,
            destination=0,
        ).copy()
    ).float()

    image_tensor = (
        image_tensor
        .unsqueeze(0)
        .to(device)
    )

    with torch.no_grad():
        logits = model(
            image_tensor
        )

        probabilities = torch.sigmoid(
            logits
        )

    probability_map = (
        probabilities[0, 0]
        .detach()
        .cpu()
        .numpy()
    )

    selected_threshold = 0.30

    prediction = (
        probability_map >= selected_threshold
    ).astype(np.uint8)

    dice = dice_score(
        ground_truth,
        prediction,
    )

    iou = iou_score(
        ground_truth,
        prediction,
    )

    comparison = np.zeros(
        (*ground_truth.shape, 3),
        dtype=np.float32,
    )

    # Red = ground truth.
    # Green = prediction.
    # Yellow = overlap.
    comparison[..., 0] = ground_truth
    comparison[..., 1] = prediction

    figure, axes = plt.subplots(
        nrows=2,
        ncols=4,
        figsize=(16, 8),
    )

    for channel_index in range(4):
        axes[0, channel_index].imshow(
            image[..., channel_index],
            cmap="gray",
        )

        axes[0, channel_index].set_title(
            f"Channel {channel_index}"
        )

        axes[0, channel_index].axis(
            "off"
        )

    axes[1, 0].imshow(
        ground_truth,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[1, 0].set_title(
        "Ground Truth\n"
        f"Pixels: {int(ground_truth.sum())}"
    )

    axes[1, 0].axis("off")

    probability_image = axes[1, 1].imshow(
        probability_map,
        cmap="magma",
        vmin=0,
        vmax=1,
    )

    axes[1, 1].set_title(
        "Tumor Probability"
    )

    axes[1, 1].axis("off")

    figure.colorbar(
        probability_image,
        ax=axes[1, 1],
        fraction=0.046,
        pad=0.04,
    )

    axes[1, 2].imshow(
        prediction,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[1, 2].set_title(
        "U-Net Prediction\n"
        f"Threshold={selected_threshold:.2f}, "
        f"Pixels={int(prediction.sum())}"
    )

    axes[1, 2].axis("off")

    axes[1, 3].imshow(
        comparison
    )

    axes[1, 3].set_title(
        "GT vs Prediction\n"
        f"Dice={dice:.4f}, "
        f"IoU={iou:.4f}"
    )

    axes[1, 3].axis("off")

    figure.suptitle(
        "Best U-Net Validation Prediction\n"
        f"Epoch {checkpoint['epoch']}, "
        f"Volume {sample['volume_id']}, "
        f"Slice {sample['slice_id']}",
        fontsize=15,
    )

    figure.tight_layout(
        rect=(0, 0, 1, 0.93)
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        FIGURES_DIR
        / (
            f"unet_volume_"
            f"{sample['volume_id']}_"
            f"slice_{sample['slice_id']}.png"
        )
    )

    figure.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figure)

    print()
    print("Best checkpoint epoch:", checkpoint["epoch"])
    print(
        "Saved validation Dice:",
        checkpoint["validation_dice"],
    )
    print("Volume ID:", sample["volume_id"])
    print("Slice ID:", sample["slice_id"])
    print(
        "Ground-truth tumor pixels:",
        int(ground_truth.sum()),
    )
    print(
        "Predicted tumor pixels:",
        int(prediction.sum()),
    )
    print(f"Slice Dice: {dice:.4f}")
    print(f"Slice IoU:  {iou:.4f}")
    print("Saved figure:", output_path)
    print(
    "Probability threshold:",
    selected_threshold,
    )


if __name__ == "__main__":
    main()