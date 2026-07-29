# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

from src.data_loading import (
    get_split_files,
    load_h5_slice,
)


train_files = get_split_files("train")
validation_files = get_split_files("validation")
test_files = get_split_files("test")

train_tumor_files = get_split_files(
    "train",
    tumor_only=True,
)

print("Train slices:", len(train_files))
print("Validation slices:", len(validation_files))
print("Test slices:", len(test_files))
print("Train tumor slices:", len(train_tumor_files))

sample = load_h5_slice(train_files[0])

print("\nLoaded sample:")
print("File:", sample["file_path"].name)
print("Volume ID:", sample["volume_id"])
print("Slice ID:", sample["slice_id"])
print("Image shape:", sample["image"].shape)
print(
    "Mask channels shape:",
    sample["mask_channels"].shape,
)
print(
    "Whole tumor shape:",
    sample["whole_tumor"].shape,
)
print(
    "Whole tumor pixels:",
    int(sample["whole_tumor"].sum()),
)