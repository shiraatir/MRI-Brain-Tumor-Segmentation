# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

import numpy as np

from src.metrics import dice_score, iou_score


def run_test(
    test_name: str,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    expected_dice: float,
    expected_iou: float,
) -> None:
    """Run one metric test and verify the expected values."""
    dice = dice_score(prediction, ground_truth)
    iou = iou_score(prediction, ground_truth)

    print(f"\n{test_name}")
    print(f"Dice: {dice:.4f}")
    print(f"IoU:  {iou:.4f}")

    assert np.isclose(dice, expected_dice)
    assert np.isclose(iou, expected_iou)


# Test 1: perfect overlap
ground_truth = np.array(
    [
        [0, 1],
        [0, 1],
    ]
)

prediction = ground_truth.copy()

run_test(
    test_name="Perfect overlap",
    prediction=prediction,
    ground_truth=ground_truth,
    expected_dice=1.0,
    expected_iou=1.0,
)


# Test 2: no overlap
prediction = np.array(
    [
        [1, 0],
        [1, 0],
    ]
)

run_test(
    test_name="No overlap",
    prediction=prediction,
    ground_truth=ground_truth,
    expected_dice=0.0,
    expected_iou=0.0,
)


# Test 3: partial overlap
prediction = np.array(
    [
        [0, 1],
        [1, 0],
    ]
)

# Intersection = 1
# Prediction size = 2
# Ground-truth size = 2
# Union = 3
run_test(
    test_name="Partial overlap",
    prediction=prediction,
    ground_truth=ground_truth,
    expected_dice=0.5,
    expected_iou=1.0 / 3.0,
)


# Test 4: both masks are empty
prediction = np.zeros((2, 2), dtype=np.uint8)
ground_truth = np.zeros((2, 2), dtype=np.uint8)

run_test(
    test_name="Both masks empty",
    prediction=prediction,
    ground_truth=ground_truth,
    expected_dice=1.0,
    expected_iou=1.0,
)

print("\nAll metric tests passed.")