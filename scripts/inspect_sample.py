# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
MRI Final Project
Initial inspection of a BraTS volume and its segmentation masks.
"""

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_h5_file(file_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load the image and mask arrays from one H5 slice."""
    with h5py.File(file_path, "r") as h5_file:
        image = h5_file["image"][:]
        mask = h5_file["mask"][:]

    return image, mask


# Inspect one complete volume.
volume_number = 100

# The slice number cannot be sorted correctly as plain text:
# slice_100 would otherwise appear before slice_20.
volume_files = list(DATA_DIR.glob(f"volume_{volume_number}_slice_*.h5"))

if not volume_files:
    raise FileNotFoundError(
        f"No slices were found for volume {volume_number}."
    )


def extract_slice_number(file_path: Path) -> int:
    """Extract the integer after '_slice_' from the filename."""
    return int(file_path.stem.split("_slice_")[1])


volume_files = sorted(volume_files, key=extract_slice_number)

# Find the slice containing the largest total tumor-mask area.
best_file = None
largest_mask_area = -1

for file_path in volume_files:
    _, mask = load_h5_file(file_path)
    current_area = int(np.any(mask > 0, axis=-1).sum())

    if current_area > largest_mask_area:
        largest_mask_area = current_area
        best_file = file_path

if best_file is None:
    raise RuntimeError("Could not select a slice.")

image, mask = load_h5_file(best_file)
whole_tumor = np.any(mask > 0, axis=-1)

print("Selected file:", best_file.name)
print("Image shape:", image.shape)
print("Mask shape:", mask.shape)
print("Whole-tumor pixels:", int(whole_tumor.sum()))

# Display the four image channels, the three mask channels,
# and the combined whole-tumor mask.
figure, axes = plt.subplots(2, 4, figsize=(16, 8))

for channel_index in range(4):
    axes[0, channel_index].imshow(
        image[:, :, channel_index],
        cmap="gray"
    )
    axes[0, channel_index].set_title(
        f"Image channel {channel_index}"
    )
    axes[0, channel_index].axis("off")

for mask_index in range(3):
    axes[1, mask_index].imshow(
        mask[:, :, mask_index],
        cmap="gray"
    )
    axes[1, mask_index].set_title(
        f"Mask channel {mask_index}"
    )
    axes[1, mask_index].axis("off")

axes[1, 3].imshow(
    image[:, :, 0],
    cmap="gray"
)
axes[1, 3].imshow(
    whole_tumor,
    alpha=0.4
)
axes[1, 3].set_title("Combined whole-tumor mask")
axes[1, 3].axis("off")

figure.suptitle(best_file.name)
figure.tight_layout()

output_path = OUTPUT_DIR / "volume_100_overview.png"
figure.savefig(output_path, dpi=150, bbox_inches="tight")
plt.close(figure)

print("Saved figure to:", output_path)