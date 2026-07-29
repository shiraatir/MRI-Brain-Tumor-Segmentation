# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Create the qualitative test examples required for the final report.

For each selected patient volume, the script chooses the slice with
the largest ground-truth whole-tumor area. The same slice is then
evaluated and displayed for both the classical baseline and U-Net.

The locked model configurations are not changed.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D

from src.baseline import predict_whole_tumor
from src.data_loading import (
    get_split_files,
    load_h5_slice,
)
from src.dataset import BraTSSliceDataset
from src.metrics import (
    dice_score,
    iou_score,
)
from src.unet import UNet2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SELECTION_PATH = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "qualitative_example_selection.csv"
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

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "checkpoints"
    / "best_unet.pt"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "qualitative_examples"
)

OUTPUT_TABLE_PATH = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "qualitative_example_slices.csv"
)


CATEGORY_TITLES = {
    "both_models_performed_well": (
        "Best Joint-Performance Case"
    ),
    "both_models_performed_poorly": (
        "Both Models Performed Poorly"
    ),
    "unet_good_baseline_poor": (
        "U-Net Performed Well, Baseline Performed Poorly"
    ),
    "baseline_good_unet_poor": (
        "Baseline Performed Well, U-Net Performed Poorly"
    ),
    "closest_case_to_baseline_advantage": (
        "Closest Available Case to a Baseline Advantage"
    ),
}


def load_json(path: Path) -> dict:
    """Load one JSON configuration file."""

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
    """Load the locked U-Net checkpoint."""

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
    )

    model = UNet2D(
        in_channels=4,
        out_channels=1,
        base_channels=int(
            configuration["base_channels"]
        ),
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint


def select_largest_tumor_slices(
    selected_volume_ids: set[int],
) -> dict[int, dict]:
    """
    For each selected patient, find the test slice with the
    largest ground-truth whole-tumor area.
    """

    test_files = get_split_files(
        split="test",
        tumor_only=False,
    )

    selected_slices: dict[int, dict] = {}

    print("Selecting representative slices")
    print("-------------------------------")

    for file_index, file_path in enumerate(
        test_files,
        start=1,
    ):
        sample = load_h5_slice(
            file_path
        )

        volume_id = int(
            sample["volume_id"]
        )

        if volume_id not in selected_volume_ids:
            continue

        tumor_area = int(
            sample["whole_tumor"].sum()
        )

        current_selection = selected_slices.get(
            volume_id
        )

        if (
            current_selection is None
            or tumor_area
            > current_selection["tumor_area"]
        ):
            selected_slices[volume_id] = {
                "file_path": Path(file_path),
                "slice_id": int(
                    sample["slice_id"]
                ),
                "tumor_area": tumor_area,
            }

        if file_index % 1000 == 0:
            print(
                f"Checked {file_index}/"
                f"{len(test_files)} slices"
            )

    missing_volume_ids = (
        selected_volume_ids
        - set(selected_slices)
    )

    if missing_volume_ids:
        raise RuntimeError(
            "Could not find slices for volumes: "
            f"{sorted(missing_volume_ids)}"
        )

    return selected_slices


def get_display_limits(
    image_channel: np.ndarray,
) -> tuple[float, float]:
    """Calculate robust display limits for one MRI channel."""

    nonzero_values = image_channel[
        image_channel != 0
    ]

    if nonzero_values.size == 0:
        return 0.0, 1.0

    lower = float(
        np.percentile(
            nonzero_values,
            1,
        )
    )

    upper = float(
        np.percentile(
            nonzero_values,
            99,
        )
    )

    if upper <= lower:
        upper = lower + 1.0

    return lower, upper


def add_mask_contour(
    axis: plt.Axes,
    mask: np.ndarray,
    color: str,
) -> None:
    """Add a contour only when the mask is not empty."""

    if np.any(mask):
        axis.contour(
            mask.astype(float),
            levels=[0.5],
            colors=[color],
            linewidths=1.5,
        )


def create_example_figure(
    category: str,
    volume_id: int,
    slice_id: int,
    raw_image: np.ndarray,
    ground_truth: np.ndarray,
    baseline_prediction: np.ndarray,
    unet_prediction: np.ndarray,
    baseline_slice_dice: float,
    baseline_slice_iou: float,
    unet_slice_dice: float,
    unet_slice_iou: float,
    baseline_volume_dice: float,
    unet_volume_dice: float,
    probability_threshold: float,
) -> Path:
    """Create and save one qualitative comparison figure."""

    category_title = CATEGORY_TITLES.get(
        category,
        category.replace("_", " ").title(),
    )

    figure, axes = plt.subplots(
        nrows=2,
        ncols=4,
        figsize=(16, 8),
    )

    for channel_index in range(4):
        channel = raw_image[
            ...,
            channel_index
        ]

        vmin, vmax = get_display_limits(
            channel
        )

        axes[0, channel_index].imshow(
            channel,
            cmap="gray",
            vmin=vmin,
            vmax=vmax,
        )

        axes[0, channel_index].set_title(
            f"MRI Channel {channel_index}"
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
        f"Tumor pixels: "
        f"{int(ground_truth.sum())}"
    )

    axes[1, 0].axis("off")

    axes[1, 1].imshow(
        baseline_prediction,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[1, 1].set_title(
        "Classical Baseline\n"
        f"Dice={baseline_slice_dice:.3f}, "
        f"IoU={baseline_slice_iou:.3f}"
    )

    axes[1, 1].axis("off")

    axes[1, 2].imshow(
        unet_prediction,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[1, 2].set_title(
        "U-Net Prediction\n"
        f"Threshold={probability_threshold:.2f}\n"
        f"Dice={unet_slice_dice:.3f}, "
        f"IoU={unet_slice_iou:.3f}"
    )

    axes[1, 2].axis("off")

    overlay_channel = raw_image[
        ...,
        0
    ]

    overlay_vmin, overlay_vmax = (
        get_display_limits(
            overlay_channel
        )
    )

    axes[1, 3].imshow(
        overlay_channel,
        cmap="gray",
        vmin=overlay_vmin,
        vmax=overlay_vmax,
    )

    add_mask_contour(
        axis=axes[1, 3],
        mask=ground_truth,
        color="yellow",
    )

    add_mask_contour(
        axis=axes[1, 3],
        mask=baseline_prediction,
        color="red",
    )

    add_mask_contour(
        axis=axes[1, 3],
        mask=unet_prediction,
        color="cyan",
    )

    axes[1, 3].set_title(
        "Segmentation Contours"
    )

    axes[1, 3].axis("off")

    legend_handles = [
        Line2D(
            [0],
            [0],
            color="yellow",
            linewidth=2,
            label="Ground Truth",
        ),
        Line2D(
            [0],
            [0],
            color="red",
            linewidth=2,
            label="Baseline",
        ),
        Line2D(
            [0],
            [0],
            color="cyan",
            linewidth=2,
            label="U-Net",
        ),
    ]

    axes[1, 3].legend(
        handles=legend_handles,
        loc="lower right",
        fontsize=8,
    )

    figure.suptitle(
        f"{category_title}\n"
        f"Volume {volume_id}, Slice {slice_id} | "
        f"Volume Dice: Baseline={baseline_volume_dice:.3f}, "
        f"U-Net={unet_volume_dice:.3f}",
        fontsize=15,
    )

    figure.tight_layout(
        rect=(0, 0, 1, 0.92)
    )

    output_path = (
        FIGURES_DIR
        / (
            f"{category}_"
            f"volume_{volume_id}_"
            f"slice_{slice_id}.png"
        )
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    return output_path


def main() -> None:
    if not SELECTION_PATH.exists():
        raise FileNotFoundError(
            f"Selection table not found: "
            f"{SELECTION_PATH}"
        )

    selection_table = pd.read_csv(
        SELECTION_PATH
    )

    selected_volume_ids = {
        int(volume_id)
        for volume_id
        in selection_table["volume_id"]
    }

    unet_configuration = load_json(
        UNET_CONFIGURATION_PATH
    )

    baseline_configuration = load_json(
        BASELINE_CONFIGURATION_PATH
    )

    probability_threshold = float(
        unet_configuration[
            "probability_threshold"
        ]
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)
    print(
        "Locked U-Net threshold:",
        probability_threshold,
    )

    model, checkpoint = load_unet(
        device=device,
        configuration=unet_configuration,
    )

    print(
        "Locked U-Net epoch:",
        checkpoint["epoch"],
    )

    selected_slices = (
        select_largest_tumor_slices(
            selected_volume_ids
        )
    )

    test_dataset = BraTSSliceDataset(
        split="test",
        tumor_only=False,
    )

    dataset_path_to_index = {
        str(
            Path(file_path)
            .expanduser()
            .resolve()
        ): index
        for index, file_path
        in enumerate(
            test_dataset.file_paths
        )
    }

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_rows = []

    for selection_row in (
        selection_table.itertuples(
            index=False
        )
    ):
        category = str(
            selection_row.category
        )

        volume_id = int(
            selection_row.volume_id
        )

        selected_slice = selected_slices[
            volume_id
        ]

        file_path = Path(
            selected_slice["file_path"]
        )

        resolved_file_path = str(
            file_path
            .expanduser()
            .resolve()
        )

        if (
            resolved_file_path
            not in dataset_path_to_index
        ):
            raise RuntimeError(
                "Selected file is not present in "
                f"BraTSSliceDataset: {file_path}"
            )

        dataset_index = dataset_path_to_index[
            resolved_file_path
        ]

        dataset_sample = test_dataset[
            dataset_index
        ]

        raw_sample = load_h5_slice(
            file_path
        )

        slice_id = int(
            raw_sample["slice_id"]
        )

        if (
            int(dataset_sample["volume_id"])
            != volume_id
            or int(dataset_sample["slice_id"])
            != slice_id
        ):
            raise RuntimeError(
                "Raw sample and dataset sample "
                "do not match."
            )

        raw_image = raw_sample[
            "image"
        ]

        ground_truth = raw_sample[
            "whole_tumor"
        ].astype(np.uint8)

        baseline_prediction = (
            predict_whole_tumor(
                image=raw_image,
                threshold=float(
                    baseline_configuration[
                        "anomaly_threshold"
                    ]
                ),
                aggregation=str(
                    baseline_configuration[
                        "aggregation"
                    ]
                ),
                minimum_component_size=int(
                    baseline_configuration[
                        "minimum_component_size"
                    ]
                ),
                opening_iterations=int(
                    baseline_configuration[
                        "opening_iterations"
                    ]
                ),
                closing_iterations=int(
                    baseline_configuration[
                        "closing_iterations"
                    ]
                ),
            )
            .astype(np.uint8)
        )

        input_tensor = (
            dataset_sample["image"]
            .unsqueeze(0)
            .to(device)
        )

        with torch.inference_mode():
            probability_map = torch.sigmoid(
                model(input_tensor)
            )[0, 0]

        unet_prediction = (
            probability_map
            .ge(probability_threshold)
            .detach()
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

        baseline_slice_dice = dice_score(
            ground_truth,
            baseline_prediction,
        )

        baseline_slice_iou = iou_score(
            ground_truth,
            baseline_prediction,
        )

        unet_slice_dice = dice_score(
            ground_truth,
            unet_prediction,
        )

        unet_slice_iou = iou_score(
            ground_truth,
            unet_prediction,
        )

        output_path = create_example_figure(
            category=category,
            volume_id=volume_id,
            slice_id=slice_id,
            raw_image=raw_image,
            ground_truth=ground_truth,
            baseline_prediction=baseline_prediction,
            unet_prediction=unet_prediction,
            baseline_slice_dice=baseline_slice_dice,
            baseline_slice_iou=baseline_slice_iou,
            unet_slice_dice=unet_slice_dice,
            unet_slice_iou=unet_slice_iou,
            baseline_volume_dice=float(
                selection_row.baseline_dice
            ),
            unet_volume_dice=float(
                selection_row.unet_dice
            ),
            probability_threshold=(
                probability_threshold
            ),
        )

        output_rows.append(
            {
                "category": category,
                "volume_id": volume_id,
                "selected_slice_id": slice_id,
                "ground_truth_pixels": int(
                    ground_truth.sum()
                ),
                "baseline_predicted_pixels": int(
                    baseline_prediction.sum()
                ),
                "unet_predicted_pixels": int(
                    unet_prediction.sum()
                ),
                "baseline_slice_dice": (
                    baseline_slice_dice
                ),
                "baseline_slice_iou": (
                    baseline_slice_iou
                ),
                "unet_slice_dice": (
                    unet_slice_dice
                ),
                "unet_slice_iou": (
                    unet_slice_iou
                ),
                "baseline_volume_dice": float(
                    selection_row.baseline_dice
                ),
                "unet_volume_dice": float(
                    selection_row.unet_dice
                ),
                "figure_path": str(
                    output_path
                ),
            }
        )

        print()
        print(
            f"Created {category}:"
        )
        print(
            f"  Volume {volume_id}, "
            f"slice {slice_id}"
        )
        print(
            f"  Baseline slice Dice: "
            f"{baseline_slice_dice:.4f}"
        )
        print(
            f"  U-Net slice Dice: "
            f"{unet_slice_dice:.4f}"
        )
        print(
            f"  Saved: {output_path}"
        )

    output_table = pd.DataFrame(
        output_rows
    )

    OUTPUT_TABLE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_table.to_csv(
        OUTPUT_TABLE_PATH,
        index=False,
    )

    print()
    print("Completed qualitative examples")
    print("==============================")
    print(
        output_table[
            [
                "category",
                "volume_id",
                "selected_slice_id",
                "baseline_slice_dice",
                "unet_slice_dice",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    print()
    print(
        "Saved selection details:",
        OUTPUT_TABLE_PATH,
    )


if __name__ == "__main__":
    main()