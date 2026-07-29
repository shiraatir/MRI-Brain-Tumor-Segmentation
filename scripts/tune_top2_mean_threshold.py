# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Tune the classical baseline threshold on the complete validation set.

Threshold selection is based on mean volume-level Dice.
The test set is not used.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.baseline import (
    compute_anomaly_score,
    create_brain_mask,
    create_prediction_from_anomaly_score,
)
from src.data_loading import (
    get_split_files,
    load_h5_slice,
    parse_h5_filename,
)
from src.metrics import dice_score, iou_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "results" / "tables"


def group_validation_files_by_volume() -> dict[int, list[Path]]:
    """Group validation slice paths according to patient volume."""

    grouped_files = defaultdict(list)

    validation_files = get_split_files(
        split="validation",
        tumor_only=False,
    )

    for file_path in validation_files:
        volume_id, _ = parse_h5_filename(file_path)
        grouped_files[volume_id].append(file_path)

    # Ensure that the slices of each patient are ordered from 0 to 154.
    for volume_id in grouped_files:
        grouped_files[volume_id].sort(
            key=lambda path: parse_h5_filename(path)[1]
        )

    return dict(
        sorted(grouped_files.items())
    )


def main() -> None:
    thresholds = [
    2.4,
    2.5,
    2.6,
    2.7,
    2.8,
    2.9,
    ]

    minimum_component_size = 50
    opening_iterations = 1
    closing_iterations = 2

    grouped_files = group_validation_files_by_volume()

    print(
        "Number of validation volumes:",
        len(grouped_files),
    )

    detailed_results = []

    for volume_number, (
        volume_id,
        volume_files,
    ) in enumerate(
        grouped_files.items(),
        start=1,
    ):
        ground_truth_slices = []

        prediction_slices = {
            threshold: []
            for threshold in thresholds
        }

        for file_path in volume_files:
            sample = load_h5_slice(file_path)

            image = sample["image"]
            ground_truth = sample["whole_tumor"]

            brain_mask = create_brain_mask(image)

            anomaly_score = compute_anomaly_score(
            image=image,
            brain_mask=brain_mask,
            aggregation="top2_mean",
            )

            ground_truth_slices.append(
                ground_truth
            )

            # Reuse the same anomaly score for all thresholds.
            for threshold in thresholds:
                prediction = (
                    create_prediction_from_anomaly_score(
                        anomaly_score=anomaly_score,
                        brain_mask=brain_mask,
                        threshold=threshold,
                        minimum_component_size=(
                            minimum_component_size
                        ),
                        opening_iterations=(
                            opening_iterations
                        ),
                        closing_iterations=(
                            closing_iterations
                        ),
                    )
                )

                prediction_slices[
                    threshold
                ].append(prediction)

        ground_truth_volume = np.stack(
            ground_truth_slices,
            axis=0,
        )

        for threshold in thresholds:
            prediction_volume = np.stack(
                prediction_slices[threshold],
                axis=0,
            )

            dice = dice_score(
                ground_truth_volume,
                prediction_volume,
            )

            iou = iou_score(
                ground_truth_volume,
                prediction_volume,
            )

            detailed_results.append(
                {
                    "volume_id": volume_id,
                    "threshold": threshold,
                    "minimum_component_size": (
                        minimum_component_size
                    ),
                    "dice": dice,
                    "iou": iou,
                    "ground_truth_voxels": int(
                        ground_truth_volume.sum()
                    ),
                    "predicted_voxels": int(
                        prediction_volume.sum()
                    ),
                }
            )

        print(
            f"Processed volume "
            f"{volume_number}/{len(grouped_files)}: "
            f"{volume_id}"
        )

    results_table = pd.DataFrame(
        detailed_results
    )

    summary_table = (
        results_table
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
        )
        .sort_values(
            "mean_dice",
            ascending=False,
        )
    )

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    detailed_output_path = (
    TABLES_DIR
    / "baseline_top2_mean_validation_details.csv"
    )

    summary_output_path = (
        TABLES_DIR
        / "baseline_top2_mean_validation_summary.csv"
    )

    results_table.to_csv(
        detailed_output_path,
        index=False,
    )

    summary_table.to_csv(
        summary_output_path,
        index=False,
    )

    print()
    print("Validation threshold summary")
    print("----------------------------")
    print(
        summary_table.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    best_result = summary_table.iloc[0]

    print()
    print(
        "Selected threshold according to "
        "mean validation Dice:",
        float(best_result["threshold"]),
    )
    print(
        "Mean validation Dice:",
        f"{best_result['mean_dice']:.4f}",
    )
    print(
        "Mean validation IoU:",
        f"{best_result['mean_iou']:.4f}",
    )
    print()
    print(
        "Detailed results saved to:",
        detailed_output_path,
    )
    print(
        "Summary saved to:",
        summary_output_path,
    )


if __name__ == "__main__":
    main()