# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Plot U-Net validation performance as a function of the
probability threshold.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SUMMARY_PATH = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "unet_threshold_validation_summary.csv"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
)


def main() -> None:
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"Threshold summary not found: {SUMMARY_PATH}"
        )

    table = pd.read_csv(
        SUMMARY_PATH
    ).sort_values("threshold")

    best_index = table[
        "mean_dice"
    ].idxmax()

    best_row = table.loc[
        best_index
    ]

    best_threshold = float(
        best_row["threshold"]
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        FIGURES_DIR
        / "unet_threshold_tuning.png"
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        table["threshold"],
        table["mean_dice"],
        marker="o",
        label="Mean validation Dice",
    )

    plt.plot(
        table["threshold"],
        table["mean_iou"],
        marker="o",
        label="Mean validation IoU",
    )

    plt.axvline(
        best_threshold,
        linestyle="--",
        label=(
            f"Selected threshold: "
            f"{best_threshold:.2f}"
        ),
    )

    plt.scatter(
        [best_threshold],
        [best_row["mean_dice"]],
        s=80,
        zorder=5,
    )

    plt.xlabel("Probability threshold")
    plt.ylabel("Volume-level score")
    plt.title(
        "U-Net Probability-Threshold Tuning"
    )

    plt.ylim(0.75, 0.92)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    print(
        "Selected threshold:",
        best_threshold,
    )
    print(
        "Validation Dice:",
        f"{best_row['mean_dice']:.4f}",
    )
    print(
        "Validation IoU:",
        f"{best_row['mean_iou']:.4f}",
    )
    print(
        "Saved figure:",
        output_path,
    )


if __name__ == "__main__":
    main()