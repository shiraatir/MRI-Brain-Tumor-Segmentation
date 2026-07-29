# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Create training-curve figures from the saved U-Net history.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

HISTORY_PATH = (
    PROJECT_ROOT
    / "results"
    / "logs"
    / "unet_training_history.csv"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
)


def save_loss_figure(
    history: pd.DataFrame,
    best_epoch: int,
) -> Path:
    """Save training and validation loss curves."""

    output_path = (
        FIGURES_DIR
        / "unet_loss_curve.png"
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        history["epoch"],
        history["train_loss"],
        marker="o",
        label="Train loss",
    )

    plt.plot(
        history["epoch"],
        history["validation_loss"],
        marker="o",
        label="Validation loss",
    )

    plt.axvline(
        best_epoch,
        linestyle="--",
        label=f"Best epoch: {best_epoch}",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Combined BCE + Dice loss")
    plt.title("U-Net Training and Validation Loss")
    plt.xticks(history["epoch"])
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    return output_path


def save_dice_figure(
    history: pd.DataFrame,
    best_epoch: int,
) -> Path:
    """Save training and validation Dice curves."""

    output_path = (
        FIGURES_DIR
        / "unet_dice_curve.png"
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        history["epoch"],
        history["train_dice"],
        marker="o",
        label="Train Dice",
    )

    plt.plot(
        history["epoch"],
        history[
            "validation_mean_volume_dice"
        ],
        marker="o",
        label="Validation volume Dice",
    )

    plt.axvline(
        best_epoch,
        linestyle="--",
        label=f"Best epoch: {best_epoch}",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Dice")
    plt.title("U-Net Dice During Training")
    plt.xticks(history["epoch"])
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    return output_path


def save_iou_figure(
    history: pd.DataFrame,
    best_epoch: int,
) -> Path:
    """Save training and validation IoU curves."""

    output_path = (
        FIGURES_DIR
        / "unet_iou_curve.png"
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        history["epoch"],
        history["train_iou"],
        marker="o",
        label="Train IoU",
    )

    plt.plot(
        history["epoch"],
        history[
            "validation_mean_volume_iou"
        ],
        marker="o",
        label="Validation volume IoU",
    )

    plt.axvline(
        best_epoch,
        linestyle="--",
        label=f"Best epoch: {best_epoch}",
    )

    plt.xlabel("Epoch")
    plt.ylabel("IoU")
    plt.title("U-Net IoU During Training")
    plt.xticks(history["epoch"])
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    return output_path


def main() -> None:
    if not HISTORY_PATH.exists():
        raise FileNotFoundError(
            f"Training history not found: "
            f"{HISTORY_PATH}"
        )

    history = pd.read_csv(
        HISTORY_PATH
    )

    required_columns = {
        "epoch",
        "train_loss",
        "validation_loss",
        "train_dice",
        "train_iou",
        "validation_mean_volume_dice",
        "validation_mean_volume_iou",
    }

    missing_columns = (
        required_columns
        - set(history.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing training-history columns: "
            f"{sorted(missing_columns)}"
        )

    best_index = history[
        "validation_mean_volume_dice"
    ].idxmax()

    best_row = history.loc[
        best_index
    ]

    best_epoch = int(
        best_row["epoch"]
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    loss_path = save_loss_figure(
        history=history,
        best_epoch=best_epoch,
    )

    dice_path = save_dice_figure(
        history=history,
        best_epoch=best_epoch,
    )

    iou_path = save_iou_figure(
        history=history,
        best_epoch=best_epoch,
    )

    print("Best epoch:", best_epoch)
    print(
        "Best validation Dice:",
        f"{best_row['validation_mean_volume_dice']:.4f}",
    )
    print(
        "Validation IoU at best epoch:",
        f"{best_row['validation_mean_volume_iou']:.4f}",
    )
    print()
    print("Saved figures:")
    print(loss_path)
    print(dice_path)
    print(iou_path)


if __name__ == "__main__":
    main()