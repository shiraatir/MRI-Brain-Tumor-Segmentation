# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

from pathlib import Path
import re
import h5py
import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[1]
data_dir = project_root / "data"

h5_files = sorted(data_dir.glob("*.h5"))

print("Total H5 files:", len(h5_files))

records = []

pattern = re.compile(r"volume_(\d+)_slice_(\d+)\.h5")

for file_path in h5_files:
    match = pattern.match(file_path.name)
    if match is None:
        continue

    volume_id = int(match.group(1))
    slice_id = int(match.group(2))

    with h5py.File(file_path, "r") as h5_file:
        mask = h5_file["mask"][:]

    whole_tumor = np.any(mask > 0, axis=-1)
    tumor_pixels = int(whole_tumor.sum())
    has_tumor = tumor_pixels > 0

    records.append({
        "file_name": file_path.name,
        "volume_id": volume_id,
        "slice_id": slice_id,
        "tumor_pixels": tumor_pixels,
        "has_tumor": has_tumor,
    })

df = pd.DataFrame(records)

print("\nFirst rows:")
print(df.head())

print("\nNumber of unique volumes:", df["volume_id"].nunique())

summary = df.groupby("volume_id").agg(
    num_slices=("slice_id", "count"),
    num_tumor_slices=("has_tumor", "sum"),
    max_tumor_pixels=("tumor_pixels", "max"),
    mean_tumor_pixels=("tumor_pixels", "mean"),
).reset_index()

print("\nVolume summary:")
print(summary.head())

print("\nSlices per volume statistics:")
print(summary["num_slices"].describe())

print("\nTumor slices per volume statistics:")
print(summary["num_tumor_slices"].describe())

results_dir = project_root / "results" / "tables"
results_dir.mkdir(parents=True, exist_ok=True)

df.to_csv(results_dir / "slice_level_summary.csv", index=False)
summary.to_csv(results_dir / "volume_level_summary.csv", index=False)

print("\nSaved:")
print(results_dir / "slice_level_summary.csv")
print(results_dir / "volume_level_summary.csv")