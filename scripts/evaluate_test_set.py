# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Final evaluation of the locked classical baseline and U-Net
on the complete test set.

Important:
- All model and threshold decisions were made using Train and Validation.
- The Test set is used only for this final evaluation.
- Metrics are calculated separately for each patient volume.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from torch.utils.data import DataLoader

from src.baseline import predict_whole_tumor
from src.data_loading import (
    get_split_files,
    load_h5_slice,
)
from src.dataset import BraTSSliceDataset
from src.unet import UNet2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "checkpoints"
    / "best_unet.pt"
)

UNET_CONFIGURATION_PATH = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "selected_unet_configuration.json"
)

BASELINE_CONFIGURATION_PATH = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "selected_baseline_configuration.json"
)

TABLES_DIR = (
    PROJECT_ROOT
    / "results"
    / "tables"
)


def new_count_dictionary() -> dict[str, float]:
    """Create an empty set of binary segmentation counts."""

    return {
        "intersection": 0.0,
        "predicted_size": 0.0,
        "target_size": 0.0,
    }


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


def load_json(path: Path) -> dict:
    """Load a JSON configuration file."""

    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as input_file:
        return json.load(input_file)


def load_unet(
    device: torch.device,
    configuration: dict,
) -> tuple[UNet2D, dict]:
    """Load the locked best U-Net checkpoint."""

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"U-Net checkpoint not found: "
            f"{CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
    )

    base_channels = int(
        configuration["base_channels"]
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


def evaluate_unet(
    device: torch.device,
    model: UNet2D,
    probability_threshold: float,
) -> dict[int, dict[str, float]]:
    """Evaluate the U-Net on all test slices."""

    dataset = BraTSSliceDataset(
        split="test",
        tumor_only=False,
    )

    number_of_workers = (
        4 if device.type == "cuda" else 0
    )

    data_loader = DataLoader(
        dataset=dataset,
        batch_size=8,
        shuffle=False,
        num_workers=number_of_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(
            number_of_workers > 0
        ),
    )

    counts = defaultdict(
        new_count_dictionary
    )

    print()
    print("Evaluating U-Net")
    print("----------------")
    print("Test slices:", len(dataset))
    print(
        "Probability threshold:",
        probability_threshold,
    )

    with torch.inference_mode():
        for batch_index, batch in enumerate(
            data_loader,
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

            probabilities = torch.sigmoid(
                model(images)
            )

            predictions = (
                probabilities
                >= probability_threshold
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

            target_sizes = (
                targets
                .sum(dim=(1, 2, 3))
                .detach()
                .cpu()
                .tolist()
            )

            volume_ids = (
                batch["volume_id"]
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
                    int(volume_id)
                ]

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
                    f"Processed U-Net batch "
                    f"{batch_index}/{len(data_loader)}"
                )

    return dict(counts)


def evaluate_baseline(
    configuration: dict,
) -> dict[int, dict[str, float]]:
    """Evaluate the locked classical baseline on all test slices."""

    test_files = get_split_files(
        split="test",
        tumor_only=False,
    )

    counts = defaultdict(
        new_count_dictionary
    )

    print()
    print("Evaluating classical baseline")
    print("-----------------------------")
    print("Test slices:", len(test_files))
    print(
        "Aggregation:",
        configuration["aggregation"],
    )
    print(
        "Anomaly threshold:",
        configuration[
            "anomaly_threshold"
        ],
    )

    for file_index, file_path in enumerate(
        test_files,
        start=1,
    ):
        sample = load_h5_slice(
            file_path
        )

        prediction = predict_whole_tumor(
            image=sample["image"],
            threshold=float(
                configuration[
                    "anomaly_threshold"
                ]
            ),
            aggregation=str(
                configuration["aggregation"]
            ),
            minimum_component_size=int(
                configuration[
                    "minimum_component_size"
                ]
            ),
            opening_iterations=int(
                configuration[
                    "opening_iterations"
                ]
            ),
            closing_iterations=int(
                configuration[
                    "closing_iterations"
                ]
            ),
        ).astype(bool)

        target = sample[
            "whole_tumor"
        ].astype(bool)

        intersection = float(
            np.logical_and(
                prediction,
                target,
            ).sum()
        )

        predicted_size = float(
            prediction.sum()
        )

        target_size = float(
            target.sum()
        )

        volume_counts = counts[
            int(sample["volume_id"])
        ]

        volume_counts[
            "intersection"
        ] += intersection

        volume_counts[
            "predicted_size"
        ] += predicted_size

        volume_counts[
            "target_size"
        ] += target_size

        if file_index % 1000 == 0:
            print(
                f"Processed baseline slice "
                f"{file_index}/{len(test_files)}"
            )

    return dict(counts)


def create_comparison_table(
    baseline_counts: dict[
        int,
        dict[str, float],
    ],
    unet_counts: dict[
        int,
        dict[str, float],
    ],
) -> pd.DataFrame:
    """Create one comparison row for each test patient."""

    baseline_volume_ids = set(
        baseline_counts
    )

    unet_volume_ids = set(
        unet_counts
    )

    if baseline_volume_ids != unet_volume_ids:
        raise RuntimeError(
            "The two methods were not evaluated "
            "on the same test volumes."
        )

    rows = []

    for volume_id in sorted(
        baseline_volume_ids
    ):
        baseline = baseline_counts[
            volume_id
        ]

        unet = unet_counts[
            volume_id
        ]

        if (
            baseline["target_size"]
            != unet["target_size"]
        ):
            raise RuntimeError(
                "Ground-truth voxel count differs "
                f"for volume {volume_id}."
            )

        rows.append(
            {
                "volume_id": volume_id,
                "ground_truth_voxels": (
                    baseline["target_size"]
                ),
                "baseline_predicted_voxels": (
                    baseline["predicted_size"]
                ),
                "baseline_dice": dice_from_counts(
                    intersection=baseline[
                        "intersection"
                    ],
                    predicted_size=baseline[
                        "predicted_size"
                    ],
                    target_size=baseline[
                        "target_size"
                    ],
                ),
                "baseline_iou": iou_from_counts(
                    intersection=baseline[
                        "intersection"
                    ],
                    predicted_size=baseline[
                        "predicted_size"
                    ],
                    target_size=baseline[
                        "target_size"
                    ],
                ),
                "unet_predicted_voxels": (
                    unet["predicted_size"]
                ),
                "unet_dice": dice_from_counts(
                    intersection=unet[
                        "intersection"
                    ],
                    predicted_size=unet[
                        "predicted_size"
                    ],
                    target_size=unet[
                        "target_size"
                    ],
                ),
                "unet_iou": iou_from_counts(
                    intersection=unet[
                        "intersection"
                    ],
                    predicted_size=unet[
                        "predicted_size"
                    ],
                    target_size=unet[
                        "target_size"
                    ],
                ),
            }
        )

    return pd.DataFrame(rows)


def create_summary_table(
    comparison_table: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize test Dice and IoU for both methods."""

    summary_rows = []

    for method in [
        "baseline",
        "unet",
    ]:
        dice_values = comparison_table[
            f"{method}_dice"
        ]

        iou_values = comparison_table[
            f"{method}_iou"
        ]

        summary_rows.append(
            {
                "method": method,
                "number_of_volumes": len(
                    comparison_table
                ),
                "mean_dice": (
                    dice_values.mean()
                ),
                "std_dice": (
                    dice_values.std()
                ),
                "median_dice": (
                    dice_values.median()
                ),
                "mean_iou": (
                    iou_values.mean()
                ),
                "std_iou": (
                    iou_values.std()
                ),
                "median_iou": (
                    iou_values.median()
                ),
            }
        )

    return pd.DataFrame(
        summary_rows
    )


def create_correlation_table(
    comparison_table: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate Pearson correlation between model performances."""

    dice_r, dice_p = pearsonr(
        comparison_table[
            "baseline_dice"
        ],
        comparison_table[
            "unet_dice"
        ],
    )

    iou_r, iou_p = pearsonr(
        comparison_table[
            "baseline_iou"
        ],
        comparison_table[
            "unet_iou"
        ],
    )

    return pd.DataFrame(
        [
            {
                "metric": "dice",
                "pearson_r": dice_r,
                "p_value": dice_p,
            },
            {
                "metric": "iou",
                "pearson_r": iou_r,
                "p_value": iou_p,
            },
        ]
    )


def main() -> None:
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Final test evaluation")
    print("=====================")
    print("Device:", device)

    unet_configuration = load_json(
        UNET_CONFIGURATION_PATH
    )

    baseline_configuration = load_json(
        BASELINE_CONFIGURATION_PATH
    )

    model, checkpoint = load_unet(
        device=device,
        configuration=unet_configuration,
    )

    print(
        "Locked U-Net epoch:",
        checkpoint["epoch"],
    )

    print(
        "Locked U-Net threshold:",
        unet_configuration[
            "probability_threshold"
        ],
    )

    unet_counts = evaluate_unet(
        device=device,
        model=model,
        probability_threshold=float(
            unet_configuration[
                "probability_threshold"
            ]
        ),
    )

    baseline_counts = evaluate_baseline(
        configuration=baseline_configuration,
    )

    comparison_table = (
        create_comparison_table(
            baseline_counts=baseline_counts,
            unet_counts=unet_counts,
        )
    )

    if len(comparison_table) != 56:
        raise RuntimeError(
            "Expected 56 test volumes, "
            f"but evaluated {len(comparison_table)}."
        )

    summary_table = create_summary_table(
        comparison_table
    )

    correlation_table = (
        create_correlation_table(
            comparison_table
        )
    )

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_path = (
        TABLES_DIR
        / "test_model_comparison_by_volume.csv"
    )

    summary_path = (
        TABLES_DIR
        / "test_model_summary.csv"
    )

    correlation_path = (
        TABLES_DIR
        / "test_model_correlations.csv"
    )

    comparison_table.to_csv(
        comparison_path,
        index=False,
    )

    summary_table.to_csv(
        summary_path,
        index=False,
    )

    correlation_table.to_csv(
        correlation_path,
        index=False,
    )

    print()
    print("Final test summary")
    print("------------------")
    print(
        summary_table.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    print()
    print("Per-volume model correlation")
    print("----------------------------")
    print(
        correlation_table.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    print()
    print("Saved:")
    print(comparison_path)
    print(summary_path)
    print(correlation_path)


if __name__ == "__main__":
    main()