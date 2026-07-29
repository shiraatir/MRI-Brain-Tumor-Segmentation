# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

import numpy as np

from src.data_loading import (
    get_split_volume_ids,
    load_ground_truth_volume,
)
from src.metrics import dice_score, iou_score


# We use validation rather than test, so the test set remains untouched.
validation_volume_ids = get_split_volume_ids("validation")

print("Number of validation volumes:", len(validation_volume_ids))

sample_volume_id = validation_volume_ids[0]

ground_truth = load_ground_truth_volume(sample_volume_id)

print("\nSelected volume:", sample_volume_id)
print("Ground-truth volume shape:", ground_truth.shape)
print("Total tumor voxels:", int(ground_truth.sum()))


# Test 1: a perfect artificial prediction.
perfect_prediction = ground_truth.copy()

perfect_dice = dice_score(
    perfect_prediction,
    ground_truth,
)
perfect_iou = iou_score(
    perfect_prediction,
    ground_truth,
)

print("\nPerfect artificial prediction")
print(f"Dice: {perfect_dice:.4f}")
print(f"IoU:  {perfect_iou:.4f}")


# Test 2: an artificial prediction containing no tumor.
empty_prediction = np.zeros_like(ground_truth)

empty_dice = dice_score(
    empty_prediction,
    ground_truth,
)
empty_iou = iou_score(
    empty_prediction,
    ground_truth,
)

print("\nEmpty artificial prediction")
print(f"Dice: {empty_dice:.4f}")
print(f"IoU:  {empty_iou:.4f}")


assert ground_truth.shape == (155, 240, 240)
assert np.isclose(perfect_dice, 1.0)
assert np.isclose(perfect_iou, 1.0)

print("\nVolume-level evaluation test passed.")