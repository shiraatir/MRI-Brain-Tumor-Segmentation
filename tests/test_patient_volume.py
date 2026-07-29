# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

from src.data_loading import (
    get_split_volume_ids,
    load_patient_volume,
)


validation_ids = get_split_volume_ids("validation")
volume_id = validation_ids[0]

image_volume, ground_truth_volume = load_patient_volume(
    volume_id
)

print("Volume ID:", volume_id)
print("Image volume shape:", image_volume.shape)
print("Ground-truth shape:", ground_truth_volume.shape)
print("Image dtype:", image_volume.dtype)
print("Mask dtype:", ground_truth_volume.dtype)
print("Total tumor voxels:", int(ground_truth_volume.sum()))

assert image_volume.shape == (155, 240, 240, 4)
assert ground_truth_volume.shape == (155, 240, 240)

print("\nPatient-volume loading test passed.")  