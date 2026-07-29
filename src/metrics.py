# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
MRI Final Project
Binary segmentation evaluation metrics.
"""

import numpy as np


def _prepare_binary_masks(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and convert two segmentation masks to Boolean arrays."""
    prediction = np.asarray(prediction)
    ground_truth = np.asarray(ground_truth)

    if prediction.shape != ground_truth.shape:
        raise ValueError(
            "Prediction and ground truth must have the same shape. "
            f"Got {prediction.shape} and {ground_truth.shape}."
        )

    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    return prediction, ground_truth


def dice_score(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
) -> float:
    """
    Calculate the Dice similarity coefficient.

    Dice = 2 * intersection / (prediction size + ground-truth size)

    If both masks are empty, the prediction is considered correct
    and the returned score is 1.
    """
    prediction, ground_truth = _prepare_binary_masks(
        prediction,
        ground_truth,
    )

    prediction_size = int(prediction.sum())
    ground_truth_size = int(ground_truth.sum())

    if prediction_size == 0 and ground_truth_size == 0:
        return 1.0

    intersection = int(
        np.logical_and(prediction, ground_truth).sum()
    )

    return (
        2.0 * intersection
        / (prediction_size + ground_truth_size)
    )


def iou_score(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
) -> float:
    """
    Calculate the Intersection over Union.

    IoU = intersection / union

    If both masks are empty, the prediction is considered correct
    and the returned score is 1.
    """
    prediction, ground_truth = _prepare_binary_masks(
        prediction,
        ground_truth,
    )

    union = int(
        np.logical_or(prediction, ground_truth).sum()
    )

    if union == 0:
        return 1.0

    intersection = int(
        np.logical_and(prediction, ground_truth).sum()
    )

    return intersection / union