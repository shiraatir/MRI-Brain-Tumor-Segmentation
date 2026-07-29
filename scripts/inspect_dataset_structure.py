# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
MRI Final Project
Inspect the BraTS H5 structure, metadata files, image channels,
and segmentation-mask channels.
"""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

SAMPLE_FILE = DATA_DIR / "volume_100_slice_83.h5"


def print_csv_information(csv_path: Path) -> None:
    """Print basic information about one CSV metadata file."""
    if not csv_path.exists():
        print(f"\nCSV file not found: {csv_path.name}")
        return

    dataframe = pd.read_csv(csv_path)

    print(f"\n{'=' * 60}")
    print(f"CSV file: {csv_path.name}")
    print("Shape:", dataframe.shape)
    print("Columns:", list(dataframe.columns))
    print("\nFirst rows:")
    print(dataframe.head())


def inspect_h5_file(file_path: Path) -> None:
    """Inspect one H5 MRI slice and its attributes."""
    if not file_path.exists():
        raise FileNotFoundError(f"Sample file not found: {file_path}")

    print(f"\n{'=' * 60}")
    print("H5 file:", file_path.name)

    with h5py.File(file_path, "r") as h5_file:
        print("\nFile attributes:")
        if len(h5_file.attrs) == 0:
            print("No file attributes were found.")
        else:
            for attribute_name, attribute_value in h5_file.attrs.items():
                print(f"{attribute_name}: {attribute_value}")

        print("\nDatasets:", list(h5_file.keys()))

        for key in h5_file.keys():
            dataset = h5_file[key]

            print(f"\nDataset: {key}")
            print("Shape:", dataset.shape)
            print("Data type:", dataset.dtype)

            print("Dataset attributes:")
            if len(dataset.attrs) == 0:
                print("No dataset attributes were found.")
            else:
                for attribute_name, attribute_value in dataset.attrs.items():
                    print(f"{attribute_name}: {attribute_value}")

        image = h5_file["image"][:]
        mask = h5_file["mask"][:]

    print(f"\n{'=' * 60}")
    print("Image-channel statistics")

    for channel_index in range(image.shape[-1]):
        channel = image[:, :, channel_index]
        nonzero_values = channel[channel != 0]

        print(f"\nImage channel {channel_index}")
        print("Minimum:", float(channel.min()))
        print("Maximum:", float(channel.max()))
        print("Mean:", float(channel.mean()))

        if nonzero_values.size > 0:
            print("Nonzero mean:", float(nonzero_values.mean()))
            print("Nonzero standard deviation:", float(nonzero_values.std()))

    print(f"\n{'=' * 60}")
    print("Mask-channel statistics")

    for channel_index in range(mask.shape[-1]):
        channel = mask[:, :, channel_index]
        unique_values, counts = np.unique(channel, return_counts=True)

        print(f"\nMask channel {channel_index}")
        print(
            "Unique values and counts:",
            dict(zip(unique_values.tolist(), counts.tolist())),
        )
        print("Positive pixels:", int((channel > 0).sum()))

    whole_tumor = np.any(mask > 0, axis=-1)

    print("\nCombined whole-tumor mask")
    print("Unique values:", np.unique(whole_tumor))
    print("Tumor pixels:", int(whole_tumor.sum()))


def main() -> None:
    print("Data directory:", DATA_DIR.resolve())

    csv_files = sorted(DATA_DIR.glob("*.csv"))

    print("\nCSV files found:")
    for csv_file in csv_files:
        print("-", csv_file.name)

    for csv_file in csv_files:
        print_csv_information(csv_file)

    inspect_h5_file(SAMPLE_FILE)


if __name__ == "__main__":
    main()