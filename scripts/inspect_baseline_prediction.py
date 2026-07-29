# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Visual inspection of the classical segmentation baseline.

The script:
1. Selects one validation patient.
2. Finds the slice with the largest ground-truth tumor area in that patient.
3. Runs the classical baseline.
4. Computes Dice and IoU.
5. Saves a figure with the intermediate results.

The ground truth is used only to select an informative slice for
visual inspection and to calculate evaluation metrics.
It is not provided to the baseline during prediction.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.baseline import predict_whole_tumor
from src.data_loading import (
    get_split_files,
    load_h5_slice,
    parse_h5_filename,
)
from src.metrics import dice_score, iou_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def select_representative_validation_slice() -> dict:
    """
    Select the slice with the largest tumor area from the first
    validation patient.

    This selection is only for visual inspection.
    """

    validation_files = get_split_files(
        split="validation",
        tumor_only=False,
    )

    if not validation_files:
        raise RuntimeError(
            "No validation files were found."
        )

    first_volume_id, _ = parse_h5_filename(
        validation_files[0]
    )

    first_volume_files = []

    for file_path in validation_files:
        volume_id, _ = parse_h5_filename(file_path)

        if volume_id == first_volume_id:
            first_volume_files.append(file_path)
        elif first_volume_files:
            # The paths are sorted by volume and slice.
            # Once the next volume starts, we can stop.
            break

    loaded_slices = [
        load_h5_slice(file_path)
        for file_path in first_volume_files
    ]

    selected_slice = max(
        loaded_slices,
        key=lambda sample: int(
            sample["whole_tumor"].sum()
        ),
    )

    return selected_slice


def create_comparison_figure(
    sample: dict,
    intermediate_results: dict,
    dice: float,
    iou: float,
) -> Path:
    """Create and save a visual summary of the baseline."""

    image = sample["image"]
    ground_truth = sample["whole_tumor"]

    brain_mask = intermediate_results["brain_mask"]
    anomaly_score = intermediate_results["anomaly_score"]
    predicted_mask = intermediate_results["predicted_mask"]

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
        axes[0, channel_index].axis("off")

    axes[1, 0].imshow(
        ground_truth,
        cmap="gray",
        vmin=0,
        vmax=1,
    )
    axes[1, 0].set_title(
        f"Ground Truth\nPixels: {int(ground_truth.sum())}"
    )
    axes[1, 0].axis("off")

    brain_scores = anomaly_score[
        brain_mask.astype(bool)
    ]

    if brain_scores.size > 0:
        score_vmax = float(
            np.percentile(brain_scores, 99)
        )
    else:
        score_vmax = 1.0

    if score_vmax <= 0:
        score_vmax = 1.0

    axes[1, 1].imshow(
        anomaly_score,
        cmap="magma",
        vmin=0,
        vmax=score_vmax,
    )
    axes[1, 1].set_title("Anomaly Score")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(
        predicted_mask,
        cmap="gray",
        vmin=0,
        vmax=1,
    )
    axes[1, 2].set_title(
        "Baseline Prediction\n"
        f"Pixels: {int(predicted_mask.sum())}"
    )
    axes[1, 2].axis("off")

    # Red represents ground truth.
    # Green represents prediction.
    # Yellow represents overlap.
    comparison = np.zeros(
        (*ground_truth.shape, 3),
        dtype=np.float32,
    )
    comparison[..., 0] = ground_truth
    comparison[..., 1] = predicted_mask

    axes[1, 3].imshow(comparison)
    axes[1, 3].set_title(
        "GT vs Prediction\n"
        f"Dice={dice:.4f}, IoU={iou:.4f}"
    )
    axes[1, 3].axis("off")

    figure.suptitle(
        "Classical Baseline Inspection\n"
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
            f"baseline_volume_{sample['volume_id']}"
            f"_slice_{sample['slice_id']}.png"
        )
    )

    figure.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(figure)

    return output_path


def main() -> None:
    sample = select_representative_validation_slice()

    prediction_results = predict_whole_tumor(
        image=sample["image"],
        threshold=2.5,
        minimum_component_size=50,
        opening_iterations=1,
        closing_iterations=2,
        return_intermediate_results=True,
    )

    ground_truth = sample["whole_tumor"]
    predicted_mask = prediction_results[
        "predicted_mask"
    ]

    dice = dice_score(
        ground_truth,
        predicted_mask,
    )
    iou = iou_score(
        ground_truth,
        predicted_mask,
    )

    output_path = create_comparison_figure(
        sample=sample,
        intermediate_results=prediction_results,
        dice=dice,
        iou=iou,
    )

    print("Classical baseline inspection")
    print("-----------------------------")
    print("Volume ID:", sample["volume_id"])
    print("Slice ID:", sample["slice_id"])
    print("Image shape:", sample["image"].shape)
    print(
        "Ground-truth shape:",
        ground_truth.shape,
    )
    print(
        "Prediction shape:",
        predicted_mask.shape,
    )
    print(
        "Ground-truth tumor pixels:",
        int(ground_truth.sum()),
    )
    print(
        "Predicted tumor pixels:",
        int(predicted_mask.sum()),
    )
    print(f"Dice: {dice:.4f}")
    print(f"IoU:  {iou:.4f}")
    print("Saved figure:", output_path)


if __name__ == "__main__":
    main()