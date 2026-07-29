# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
MRI Final Project
Create reproducible patient-level train, validation, and test splits.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "results" / "tables"

VOLUME_SUMMARY_PATH = TABLES_DIR / "volume_level_summary.csv"
SLICE_SUMMARY_PATH = TABLES_DIR / "slice_level_summary.csv"


# Load the volume-level information created during dataset exploration.
volume_df = pd.read_csv(VOLUME_SUMMARY_PATH)

# Divide patients into approximate tumor-burden groups.
# This helps preserve a similar distribution of tumor extent in all splits.
volume_df["tumor_burden_bin"] = pd.qcut(
    volume_df["num_tumor_slices"],
    q=5,
    labels=False,
    duplicates="drop",
)

# First split: 70% train, 30% temporary validation/test pool.
train_df, temporary_df = train_test_split(
    volume_df,
    test_size=0.30,
    random_state=RANDOM_SEED,
    stratify=volume_df["tumor_burden_bin"],
)

train_df = train_df.copy()
temporary_df = temporary_df.copy()

# Divide the remaining 30% equally:
# approximately 15% validation and 15% test.
validation_df, test_df = train_test_split(
    temporary_df,
    test_size=0.50,
    random_state=RANDOM_SEED,
    stratify=temporary_df["tumor_burden_bin"],
)

validation_df = validation_df.copy()
test_df = test_df.copy()

train_df["split"] = "train"
validation_df["split"] = "validation"
test_df["split"] = "test"

split_df = pd.concat(
    [train_df, validation_df, test_df],
    ignore_index=True,
)

split_df = split_df.sort_values("volume_id").reset_index(drop=True)

# Save a volume-level split table.
volume_split_path = TABLES_DIR / "volume_data_split.csv"
split_df.to_csv(volume_split_path, index=False)

# Also attach the split to every slice.
slice_df = pd.read_csv(SLICE_SUMMARY_PATH)

slice_df = slice_df.merge(
    split_df[["volume_id", "split"]],
    on="volume_id",
    how="left",
    validate="many_to_one",
)

slice_df = slice_df.sort_values(
    ["volume_id", "slice_id"]
).reset_index(drop=True)

slice_split_path = TABLES_DIR / "slice_level_summary_with_split.csv"
slice_df.to_csv(slice_split_path, index=False)

print("\nNumber of volumes in each split:")
print(split_df["split"].value_counts())

print("\nTumor-slice statistics by split:")
print(
    split_df.groupby("split")["num_tumor_slices"]
    .agg(["count", "mean", "std", "min", "max"])
)

print("\nSaved:")
print(volume_split_path)
print(slice_split_path)