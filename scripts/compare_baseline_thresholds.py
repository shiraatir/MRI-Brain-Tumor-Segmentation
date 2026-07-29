# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Compare several anomaly-score thresholds on one representative
validation slice.

This is an exploratory visual check only.
The final parameter selection will later be performed over the
complete validation set.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from scripts.inspect_baseline_prediction import (
    select_representative_validation_slice,
)
from src.baseline import predict_whole_tumor
from src.metrics import dice_score, iou_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def calculate_precision_recall(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
) -> tuple[float, float]:
    """Calculate binary precision and recall."""

    ground_truth = ground_truth.astype(bool)
    prediction = prediction.astype(bool)

    true_positive = np.logical_and(
        ground_truth,
        prediction,
    ).sum()

    false_positive = np.logical_and(
        ~ground_truth,
        prediction,
    ).sum()

    false_negative = np.logical_and(
        ground_truth,
        ~prediction,
    ).sum()

    precision_denominator = (
        true_positive + false_positive
    )
    recall_denominator = (
        true_positive + false_negative
    )

    precision = (
        true_positive / precision_denominator
        if precision_denominator > 0
        else 1.0
    )

    recall = (
        true_positive / recall_denominator
        if recall_denominator > 0
        else 1.0
    )

    return float(precision), float(recall)


def main() -> None:
    sample = select_representative_validation_slice()

    image = sample["image"]
    ground_truth = sample["whole_tumor"]

    thresholds = [
    1.0,
    1.3,
    1.6,
    1.9,
    2.2,
    2.5,
    ]

    figure, axes = plt.subplots(
        nrows=2,
        ncols=3,
        figsize=(15, 10),
    )

    axes = axes.ravel()

    print(
        "Threshold | Predicted pixels | Dice   | IoU    "
        "| Precision | Recall"
    )
    print("-" * 72)

    best_threshold = None
    best_dice = -1.0

    for axis, threshold in zip(
        axes,
        thresholds,
    ):
        prediction = predict_whole_tumor(
        image=image,
        threshold=threshold,
        aggregation="top2_mean",
        minimum_component_size=50,
        opening_iterations=1,
        closing_iterations=2,
    )

        dice = dice_score(
            ground_truth,
            prediction,
        )

        iou = iou_score(
            ground_truth,
            prediction,
        )

        precision, recall = (
            calculate_precision_recall(
                ground_truth,
                prediction,
            )
        )

        if dice > best_dice:
            best_dice = dice
            best_threshold = threshold

        comparison = np.zeros(
            (*ground_truth.shape, 3),
            dtype=np.float32,
        )

        # Red = ground truth
        # Green = prediction
        # Yellow = overlap
        comparison[..., 0] = ground_truth
        comparison[..., 1] = prediction

        axis.imshow(comparison)
        axis.set_title(
            f"Threshold = {threshold}\n"
            f"Dice={dice:.3f}, "
            f"Precision={precision:.3f}, "
            f"Recall={recall:.3f}"
        )
        axis.axis("off")

        print(
            f"{threshold:9.1f} | "
            f"{int(prediction.sum()):16d} | "
            f"{dice:6.4f} | "
            f"{iou:6.4f} | "
            f"{precision:9.4f} | "
            f"{recall:6.4f}"
        )

    figure.suptitle(
        "Classical Baseline Threshold Comparison\n"
        f"Volume {sample['volume_id']}, "
        f"Slice {sample['slice_id']}",
        fontsize=15,
    )

    figure.tight_layout(
        rect=(0, 0, 1, 0.94)
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        FIGURES_DIR
        / (
            f"baseline_threshold_comparison_"
            f"volume_{sample['volume_id']}_"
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
    print(
        "Best threshold on this single slice:",
        best_threshold,
    )
    print(
        "Best Dice on this single slice:",
        f"{best_dice:.4f}",
    )
    print("Saved figure:", output_path)


if __name__ == "__main__":
    main()