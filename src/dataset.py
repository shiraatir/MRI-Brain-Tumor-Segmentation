# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
PyTorch dataset for 2D whole-tumor segmentation.

Each sample contains:
- Four MRI channels
- One binary whole-tumor mask

The medical names of the MRI channels are intentionally not assumed.
They are treated as Channel 0, Channel 1, Channel 2, and Channel 3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data_loading import (
    get_split_files,
    load_h5_slice,
)


class BraTSSliceDataset(Dataset):
    """
    PyTorch Dataset for individual 2D BraTS MRI slices.

    Input image shape in the H5 file:
        (240, 240, 4)

    Image shape returned to PyTorch:
        (4, 240, 240)

    Whole-tumor mask shape returned to PyTorch:
        (1, 240, 240)
    """

    def __init__(
        self,
        split: str,
        tumor_only: bool = False,
        file_paths: list[Path] | None = None,
    ) -> None:
        """
        Parameters
        ----------
        split:
            One of: "train", "validation", or "test".

        tumor_only:
            When True, only slices containing tumor are included.
            This option may later be used for training experiments,
            but should not be used for final validation or testing.

        file_paths:
            Optional explicit list of H5 files. This is useful for
            small smoke tests. When omitted, files are loaded from
            the saved split table.
        """

        valid_splits = {
            "train",
            "validation",
            "test",
        }

        if split not in valid_splits:
            raise ValueError(
                f"Invalid split: {split}. "
                f"Expected one of {sorted(valid_splits)}."
            )

        self.split = split
        self.tumor_only = tumor_only

        if file_paths is None:
            self.file_paths = get_split_files(
                split=split,
                tumor_only=tumor_only,
            )
        else:
            self.file_paths = [
                Path(file_path)
                for file_path in file_paths
            ]

        if not self.file_paths:
            raise RuntimeError(
                f"No files were found for split '{split}'."
            )

    def __len__(self) -> int:
        """Return the number of MRI slices in the dataset."""

        return len(self.file_paths)

    def __getitem__(
        self,
        index: int,
    ) -> dict[str, Any]:
        """
        Load and return one MRI slice.

        Returns
        -------
        dict:
            image:
                Float tensor with shape (4, 240, 240).

            mask:
                Float tensor with shape (1, 240, 240).
                Values are either 0 or 1.

            volume_id:
                Patient-volume identifier.

            slice_id:
                Slice index inside the patient volume.

            file_path:
                Path of the source H5 file.
        """

        if index < 0:
            index += len(self.file_paths)

        if index < 0 or index >= len(self.file_paths):
            raise IndexError(
                f"Dataset index {index} is out of range "
                f"for a dataset of length {len(self.file_paths)}."
            )

        sample = load_h5_slice(
            self.file_paths[index]
        )

        image = sample["image"]
        whole_tumor = sample["whole_tumor"]

        # Convert from channels-last:
        # (H, W, 4)
        #
        # To PyTorch channels-first:
        # (4, H, W)
        image = np.moveaxis(
            image,
            source=-1,
            destination=0,
        )

        # Add a one-channel dimension:
        # (H, W) -> (1, H, W)
        whole_tumor = whole_tumor[
            np.newaxis,
            ...,
        ]

        image = np.ascontiguousarray(
            image,
            dtype=np.float32,
        )

        whole_tumor = np.ascontiguousarray(
            whole_tumor,
            dtype=np.float32,
        )

        if image.shape != (4, 240, 240):
            raise ValueError(
                f"Unexpected PyTorch image shape: {image.shape}"
            )

        if whole_tumor.shape != (1, 240, 240):
            raise ValueError(
                "Unexpected whole-tumor mask shape: "
                f"{whole_tumor.shape}"
            )

        if not np.isfinite(image).all():
            raise ValueError(
                f"Non-finite image values found in "
                f"{sample['file_path']}."
            )

        if not np.isfinite(whole_tumor).all():
            raise ValueError(
                f"Non-finite mask values found in "
                f"{sample['file_path']}."
            )

        mask_values = np.unique(
            whole_tumor
        )

        if not np.isin(
            mask_values,
            [0.0, 1.0],
        ).all():
            raise ValueError(
                "The whole-tumor mask is not binary. "
                f"Found values: {mask_values}"
            )

        return {
            "image": torch.from_numpy(image),
            "mask": torch.from_numpy(whole_tumor),
            "volume_id": int(sample["volume_id"]),
            "slice_id": int(sample["slice_id"]),
            "file_path": str(sample["file_path"]),
        }