# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Create the quantitative test-result figures required for the report:
1. Dice box plot.
2. IoU box plot.
3. Baseline-versus-U-Net Dice scatter plot.
4. Baseline-versus-U-Net IoU scatter plot.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import pearsonr


PROJECT_ROOT = Path(__file__).resolve().parents[1]

COMPARISON_PATH = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "test_model_comparison_by_volume.csv"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
)


def save_box_plot(
    table: pd.DataFrame,
    metric: str,
) -> Path:
    """Save a box plot comparing the two methods."""

    baseline_column = f"baseline_{metric}"
    unet_column = f"unet_{metric}"

    output_path = (
        FIGURES_DIR
        / f"test_{metric}_boxplot.png"
    )

    figure, axis = plt.subplots(
        figsize=(7, 5)
    )

    axis.boxplot(
        [
            table[baseline_column],
            table[unet_column],
        ],
        labels=[
            "Classical baseline",
            "U-Net",
        ],
        showmeans=True,
    )

    axis.set_ylabel(
        metric.upper()
        if metric == "iou"
        else "Dice"
    )

    axis.set_title(
        f"Test-set {metric.upper() if metric == 'iou' else 'Dice'} "
        "distribution"
    )

    axis.set_ylim(0, 1.05)
    axis.grid(
        axis="y",
        alpha=0.3,
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    return output_path


def save_scatter_plot(
    table: pd.DataFrame,
    metric: str,
) -> tuple[Path, float, float]:
    """Save a patient-wise baseline-versus-U-Net scatter plot."""

    baseline_column = f"baseline_{metric}"
    unet_column = f"unet_{metric}"

    baseline_values = table[
        baseline_column
    ]

    unet_values = table[
        unet_column
    ]

    pearson_r, p_value = pearsonr(
        baseline_values,
        unet_values,
    )

    output_path = (
        FIGURES_DIR
        / f"test_{metric}_scatter.png"
    )

    figure, axis = plt.subplots(
        figsize=(6, 6)
    )

    axis.scatter(
        baseline_values,
        unet_values,
        alpha=0.75,
    )

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Equal performance",
    )

    metric_label = (
        "IoU"
        if metric == "iou"
        else "Dice"
    )

    axis.set_xlabel(
        f"Classical baseline {metric_label}"
    )

    axis.set_ylabel(
        f"U-Net {metric_label}"
    )

    axis.set_title(
        f"Patient-wise test {metric_label}\n"
        f"Pearson r = {pearson_r:.3f}"
    )

    axis.set_xlim(0, 1.02)
    axis.set_ylim(0, 1.02)
    axis.set_aspect(
        "equal",
        adjustable="box",
    )

    axis.grid(alpha=0.3)
    axis.legend()

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    return (
        output_path,
        float(pearson_r),
        float(p_value),
    )


def main() -> None:
    if not COMPARISON_PATH.exists():
        raise FileNotFoundError(
            f"Test comparison table not found: "
            f"{COMPARISON_PATH}"
        )

    table = pd.read_csv(
        COMPARISON_PATH
    )

    required_columns = {
        "volume_id",
        "baseline_dice",
        "baseline_iou",
        "unet_dice",
        "unet_iou",
    }

    missing_columns = (
        required_columns
        - set(table.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if len(table) != 56:
        raise ValueError(
            "Expected 56 test volumes, "
            f"but found {len(table)}."
        )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dice_box_path = save_box_plot(
        table=table,
        metric="dice",
    )

    iou_box_path = save_box_plot(
        table=table,
        metric="iou",
    )

    (
        dice_scatter_path,
        dice_r,
        dice_p,
    ) = save_scatter_plot(
        table=table,
        metric="dice",
    )

    (
        iou_scatter_path,
        iou_r,
        iou_p,
    ) = save_scatter_plot(
        table=table,
        metric="iou",
    )

    print("Test volumes:", len(table))
    print()
    print(
        f"Dice Pearson r: {dice_r:.4f}"
    )
    print(
        f"Dice p-value: {dice_p:.4e}"
    )
    print(
        f"IoU Pearson r: {iou_r:.4f}"
    )
    print(
        f"IoU p-value: {iou_p:.4e}"
    )

    print()
    print("Saved figures:")
    print(dice_box_path)
    print(iou_box_path)
    print(dice_scatter_path)
    print(iou_scatter_path)


if __name__ == "__main__":
    main()