# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

from pathlib import Path

import h5py

project_root = Path(__file__).resolve().parents[1]
data_dir = project_root / "data"

h5_files = sorted(data_dir.glob("*.h5"))

print("Data directory:", data_dir.resolve())
print("Number of H5 files:", len(h5_files))

if not h5_files:
    raise FileNotFoundError("No H5 files were found.")

sample_file = h5_files[0]
print("Sample file:", sample_file.name)

with h5py.File(sample_file, "r") as h5_file:
    print("Keys:", list(h5_file.keys()))

    for key in h5_file.keys():
        dataset = h5_file[key]
        print(f"{key}: shape={dataset.shape}, dtype={dataset.dtype}")