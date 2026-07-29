# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
MRI Final Project
Functions for loading BraTS H5 slices and data splits.
"""

from pathlib import Path
import re

import h5py
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"

SPLIT_TABLE_PATH = (
    TABLES_DIR / "slice_level_summary_with_split.csv"
)

FILE_PATTERN = re.compile(
    r"volume_(\d+)_slice_(\d+)\.h5"
)


def parse_h5_filename(file_path: Path) -> tuple[int, int]:
    """Extract volume ID and slice ID from a filename."""
    file_path = Path(file_path)
    match = FILE_PATTERN.fullmatch(file_path.name)

    if match is None:
        raise ValueError(
            f"Unexpected H5 filename: {file_path.name}"
        )

    volume_id = int(match.group(1))
    slice_id = int(match.group(2))

    return volume_id, slice_id


def create_whole_tumor_mask(
    mask_channels: np.ndarray,
) -> np.ndarray:
    """
    Combine the three tumor-region channels into one
    binary whole-tumor mask.
    """
    if (
        mask_channels.ndim != 3
        or mask_channels.shape[-1] != 3
    ):
        raise ValueError(
            "Expected mask shape (H, W, 3), "
            f"got {mask_channels.shape}"
        )

    whole_tumor = np.any(
        mask_channels > 0,
        axis=-1,
    )

    return whole_tumor.astype(np.uint8)


def load_h5_slice(file_path: Path) -> dict:
    """Load one MRI slice and its masks."""
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"H5 file not found: {file_path}"
        )

    with h5py.File(file_path, "r") as h5_file:
        image = h5_file["image"][:].astype(np.float32)
        mask_channels = (
            h5_file["mask"][:].astype(np.uint8)
        )

    if image.shape != (240, 240, 4):
        raise ValueError(
            f"Unexpected image shape: {image.shape}"
        )

    if mask_channels.shape != (240, 240, 3):
        raise ValueError(
            f"Unexpected mask shape: {mask_channels.shape}"
        )

    volume_id, slice_id = parse_h5_filename(file_path)

    whole_tumor = create_whole_tumor_mask(
        mask_channels
    )

    return {
        "file_path": file_path,
        "volume_id": volume_id,
        "slice_id": slice_id,
        "image": image,
        "mask_channels": mask_channels,
        "whole_tumor": whole_tumor,
    }


def load_split_table() -> pd.DataFrame:
    """Load the saved train/validation/test table."""
    if not SPLIT_TABLE_PATH.exists():
        raise FileNotFoundError(
            f"Split table not found: {SPLIT_TABLE_PATH}"
        )

    table = pd.read_csv(SPLIT_TABLE_PATH)

    required_columns = {
        "file_name",
        "volume_id",
        "slice_id",
        "has_tumor",
        "split",
    }

    missing_columns = (
        required_columns - set(table.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing split-table columns: "
            f"{sorted(missing_columns)}"
        )

    return table


def get_split_files(
    split: str,
    tumor_only: bool = False,
) -> list[Path]:
    """
    Return file paths from one data split.

    tumor_only=True may be used for training sampling
    and exploratory analysis, but not for final testing.
    """
    valid_splits = {
        "train",
        "validation",
        "test",
    }

    if split not in valid_splits:
        raise ValueError(
            f"Invalid split: {split}"
        )

    table = load_split_table()

    subset = table.loc[
        table["split"] == split
    ].copy()

    if tumor_only:
        subset = subset.loc[
            subset["has_tumor"]
        ]

    subset = subset.sort_values(
        ["volume_id", "slice_id"]
    )

    return [
        DATA_DIR / file_name
        for file_name in subset["file_name"]
    ]

def get_split_volume_ids(split: str) -> list[int]:
    """Return the sorted volume IDs belonging to one split."""
    valid_splits = {"train", "validation", "test"}

    if split not in valid_splits:
        raise ValueError(
            f"split must be one of {sorted(valid_splits)}, got {split}"
        )

    table = load_split_table()

    volume_ids = (
        table.loc[table["split"] == split, "volume_id"]
        .drop_duplicates()
        .sort_values()
        .astype(int)
        .tolist()
    )

    return volume_ids


def load_ground_truth_volume(volume_id: int) -> np.ndarray:
    """
    Load and stack all whole-tumor masks of one patient.

    Returns
    -------
    np.ndarray
        Binary array with shape (number_of_slices, 240, 240).
    """
    table = load_split_table()

    volume_rows = table.loc[
        table["volume_id"] == volume_id
    ].copy()

    if volume_rows.empty:
        raise ValueError(
            f"Volume {volume_id} was not found in the split table."
        )

    volume_rows = volume_rows.sort_values("slice_id")

    actual_slice_ids = (
        volume_rows["slice_id"]
        .astype(int)
        .tolist()
    )

    expected_slice_ids = list(range(155))

    if actual_slice_ids != expected_slice_ids:
        raise ValueError(
            f"Volume {volume_id} has missing or unordered slices. "
            f"Found {len(actual_slice_ids)} slices."
        )

    masks = []

    for file_name in volume_rows["file_name"]:
        sample = load_h5_slice(DATA_DIR / file_name)
        masks.append(sample["whole_tumor"])

    ground_truth_volume = np.stack(
        masks,
        axis=0,
    )

    return ground_truth_volume


def load_patient_volume(
    volume_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load all MRI slices and whole-tumor masks of one patient.

    Returns
    -------
    image_volume : np.ndarray
        Shape: (155, 240, 240, 4)

    ground_truth_volume : np.ndarray
        Binary whole-tumor masks with shape: (155, 240, 240)
    """
    table = load_split_table()

    volume_rows = table.loc[
        table["volume_id"] == volume_id
    ].copy()

    if volume_rows.empty:
        raise ValueError(
            f"Volume {volume_id} was not found."
        )

    volume_rows = volume_rows.sort_values("slice_id")

    actual_slice_ids = (
        volume_rows["slice_id"]
        .astype(int)
        .tolist()
    )

    expected_slice_ids = list(range(155))

    if actual_slice_ids != expected_slice_ids:
        raise ValueError(
            f"Volume {volume_id} has missing or unordered slices."
        )

    images = []
    whole_tumor_masks = []

    for file_name in volume_rows["file_name"]:
        sample = load_h5_slice(DATA_DIR / file_name)

        images.append(sample["image"])
        whole_tumor_masks.append(sample["whole_tumor"])

    image_volume = np.stack(images, axis=0)
    ground_truth_volume = np.stack(
        whole_tumor_masks,
        axis=0,
    )

    return image_volume, ground_truth_volume