# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"

metadata = pd.read_csv(DATA_DIR / "meta_data.csv")
summary = pd.read_csv(TABLES_DIR / "slice_level_summary.csv")

comparison = metadata.merge(
    summary[["volume_id", "slice_id", "has_tumor", "tumor_pixels"]],
    left_on=["volume", "slice"],
    right_on=["volume_id", "slice_id"],
    how="inner",
    validate="one_to_one",
)

comparison["target_matches_mask"] = (
    comparison["target"].astype(bool) == comparison["has_tumor"]
)

print("Target values:")
print(metadata["target"].value_counts().sort_index())

print("\nCompared slices:", len(comparison))
print("Matches:", int(comparison["target_matches_mask"].sum()))
print("Mismatches:", int((~comparison["target_matches_mask"]).sum()))

if comparison["target_matches_mask"].all():
    print("\nConfirmed: target=1 means the slice contains tumor.")
else:
    print("\nFirst mismatches:")
    print(
        comparison.loc[
            ~comparison["target_matches_mask"],
            ["volume", "slice", "target", "has_tumor", "tumor_pixels"],
        ].head(20)
    )