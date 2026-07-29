# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Classical baseline for binary whole-tumor segmentation.

The baseline does not assume the medical meaning of the four MRI channels.
They are therefore referred to only as Channel 0, Channel 1, Channel 2,
and Channel 3.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def _convert_to_channels_last(image: np.ndarray) -> np.ndarray:
    """
    Convert an MRI slice to shape (height, width, channels).

    Supported input shapes:
        (240, 240, 4)
        (4, 240, 240)
    """

    image = np.asarray(image)

    if image.ndim != 3:
        raise ValueError(
            f"Expected a 3D MRI slice, but received shape {image.shape}."
        )

    # Already in channels-last format: (H, W, 4)
    if image.shape[-1] == 4:
        return image.astype(np.float32, copy=False)

    # PyTorch-style format: (4, H, W)
    if image.shape[0] == 4:
        return np.moveaxis(image, 0, -1).astype(np.float32, copy=False)

    raise ValueError(
        "Expected four MRI channels in either the first or last dimension, "
        f"but received shape {image.shape}."
    )


def _keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """
    Keep only the largest connected component in a binary mask.
    """

    labeled_mask, number_of_components = ndi.label(mask)

    if number_of_components == 0:
        return np.zeros_like(mask, dtype=bool)

    component_sizes = np.bincount(labeled_mask.ravel())

    # Component 0 is the background and must not be selected.
    component_sizes[0] = 0

    largest_component_label = int(np.argmax(component_sizes))

    return labeled_mask == largest_component_label


def create_brain_mask(
    image: np.ndarray,
    background_epsilon: float = 1e-6,
    closing_iterations: int = 2,
) -> np.ndarray:
    """
    Estimate the brain region by separating non-zero MRI pixels
    from the zero-valued image background.

    Parameters
    ----------
    image:
        MRI slice with shape (H, W, 4) or (4, H, W).

    background_epsilon:
        Pixels whose absolute intensity is below this value in every
        channel are treated as background.

    closing_iterations:
        Number of morphological closing iterations used to connect
        small gaps in the brain mask.

    Returns
    -------
    np.ndarray:
        Boolean brain mask with shape (H, W).
    """

    image_hwc = _convert_to_channels_last(image)

    # A pixel belongs to the scanned region if it is non-zero in at
    # least one of the four channels.
    brain_mask = np.any(
        np.abs(image_hwc) > background_epsilon,
        axis=-1,
    )

    structure = np.ones((3, 3), dtype=bool)

    if closing_iterations > 0:
        brain_mask = ndi.binary_closing(
            brain_mask,
            structure=structure,
            iterations=closing_iterations,
        )

    brain_mask = ndi.binary_fill_holes(brain_mask)
    brain_mask = _keep_largest_component(brain_mask)

    return brain_mask.astype(bool)


def compute_anomaly_score(
    image: np.ndarray,
    brain_mask: np.ndarray | None = None,
    scale_epsilon: float = 1e-6,
    aggregation: str = "max",
) -> np.ndarray:
    """
    Compute a robust positive-intensity anomaly score.

    Each MRI channel is normalized independently using the median and
    median absolute deviation (MAD) measured inside the brain.

    The final score of each pixel is the maximum positive robust
    z-score among the four channels.

    A high score means that the pixel is unusually bright in at least
    one channel relative to the rest of the brain.
    """

    image_hwc = _convert_to_channels_last(image)

    if brain_mask is None:
        brain_mask = create_brain_mask(image_hwc)

    brain_mask = np.asarray(brain_mask, dtype=bool)

    if brain_mask.shape != image_hwc.shape[:2]:
        raise ValueError(
            "The brain mask must have the same spatial dimensions as the image. "
            f"Image spatial shape: {image_hwc.shape[:2]}, "
            f"mask shape: {brain_mask.shape}."
        )

    if not np.any(brain_mask):
        return np.zeros(image_hwc.shape[:2], dtype=np.float32)

    normalized_channels = np.zeros_like(image_hwc, dtype=np.float32)

    for channel_index in range(image_hwc.shape[-1]):
        channel = image_hwc[..., channel_index]
        brain_values = channel[brain_mask]

        median_value = float(np.median(brain_values))
        mad_value = float(
            np.median(np.abs(brain_values - median_value))
        )

        # 1.4826 converts MAD to an estimate comparable to standard deviation
        # for approximately Gaussian data.
        robust_scale = 1.4826 * mad_value

        # Some channels or slices may have a very small MAD.
        # In that case, fall back to the standard deviation.
        if robust_scale < scale_epsilon:
            robust_scale = float(np.std(brain_values))

        if robust_scale < scale_epsilon:
            robust_scale = 1.0

        normalized_channel = (
            channel - median_value
        ) / robust_scale

        normalized_channel[~brain_mask] = 0.0
        normalized_channels[..., channel_index] = normalized_channel

    # A tumor-related abnormality may be particularly bright in only one
    # of the MRI channels. We therefore retain the strongest positive
    # anomaly across all four channels.
        # Only positive intensity anomalies are considered.
    positive_scores = np.maximum(
        normalized_channels,
        0.0,
    )

    # Sort the four channel scores for every pixel.
    sorted_scores = np.sort(
        positive_scores,
        axis=-1,
    )

    if aggregation == "max":
        # Current approach:
        # one strongly abnormal channel is sufficient.
        anomaly_score = sorted_scores[..., -1]

    elif aggregation == "top2_mean":
        # Require support from the two strongest channels.
        anomaly_score = np.mean(
            sorted_scores[..., -2:],
            axis=-1,
        )

    elif aggregation == "second_largest":
        # Use only the second-highest channel score.
        anomaly_score = sorted_scores[..., -2]

    else:
        raise ValueError(
            "aggregation must be one of: "
            "'max', 'top2_mean', 'second_largest'. "
            f"Received: {aggregation}"
        )

    anomaly_score[~brain_mask] = 0.0

    return anomaly_score.astype(np.float32)


def remove_small_components(
    mask: np.ndarray,
    minimum_component_size: int = 50,
) -> np.ndarray:
    """
    Remove connected foreground regions smaller than the chosen size.
    """

    mask = np.asarray(mask, dtype=bool)

    if minimum_component_size < 0:
        raise ValueError("minimum_component_size cannot be negative.")

    if minimum_component_size == 0:
        return mask

    labeled_mask, number_of_components = ndi.label(mask)

    if number_of_components == 0:
        return np.zeros_like(mask, dtype=bool)

    component_sizes = np.bincount(labeled_mask.ravel())

    keep_component = component_sizes >= minimum_component_size
    keep_component[0] = False

    cleaned_mask = keep_component[labeled_mask]

    return cleaned_mask.astype(bool)


def create_prediction_from_anomaly_score(
    anomaly_score: np.ndarray,
    brain_mask: np.ndarray,
    threshold: float,
    minimum_component_size: int = 50,
    opening_iterations: int = 1,
    closing_iterations: int = 2,
) -> np.ndarray:
    """
    Convert a precomputed anomaly-score map into a binary prediction.

    This function is useful during validation tuning because the anomaly
    score can be calculated once and reused for several thresholds.
    """

    anomaly_score = np.asarray(
        anomaly_score,
        dtype=np.float32,
    )

    brain_mask = np.asarray(
        brain_mask,
        dtype=bool,
    )

    if anomaly_score.shape != brain_mask.shape:
        raise ValueError(
            "The anomaly score and brain mask must have "
            f"the same shape, got {anomaly_score.shape} "
            f"and {brain_mask.shape}."
        )

    predicted_mask = (
        (anomaly_score >= threshold)
        & brain_mask
    )

    structure = np.ones(
        (3, 3),
        dtype=bool,
    )

    if opening_iterations > 0:
        predicted_mask = ndi.binary_opening(
            predicted_mask,
            structure=structure,
            iterations=opening_iterations,
        )

    if closing_iterations > 0:
        predicted_mask = ndi.binary_closing(
            predicted_mask,
            structure=structure,
            iterations=closing_iterations,
        )

    predicted_mask = remove_small_components(
        predicted_mask,
        minimum_component_size=minimum_component_size,
    )

    return predicted_mask.astype(np.uint8)


def predict_whole_tumor(
    image: np.ndarray,
    threshold: float = 2.5,
    aggregation: str = "max",
    minimum_component_size: int = 50,
    opening_iterations: int = 1,
    closing_iterations: int = 2,
    return_intermediate_results: bool = False,
):
    """
    Predict a binary whole-tumor mask for one MRI slice.

    Pipeline:
        1. Estimate the brain mask.
        2. Compute an anomaly score using all four channels.
        3. Apply a global threshold.
        4. Remove morphological noise.
        5. Remove very small connected components.

    The threshold and component-size parameters are preliminary.
    Their final values will be selected using the validation set only.
    """

    image_hwc = _convert_to_channels_last(image)

    brain_mask = create_brain_mask(image_hwc)

    anomaly_score = compute_anomaly_score(
    image=image_hwc,
    brain_mask=brain_mask,
    aggregation=aggregation,
    )

    predicted_mask = (
        (anomaly_score >= threshold)
        & brain_mask
    )

    structure = np.ones((3, 3), dtype=bool)

    if opening_iterations > 0:
        predicted_mask = ndi.binary_opening(
            predicted_mask,
            structure=structure,
            iterations=opening_iterations,
        )

    if closing_iterations > 0:
        predicted_mask = ndi.binary_closing(
            predicted_mask,
            structure=structure,
            iterations=closing_iterations,
        )

    predicted_mask = remove_small_components(
        predicted_mask,
        minimum_component_size=minimum_component_size,
    )

    predicted_mask = predicted_mask.astype(np.uint8)

    if return_intermediate_results:
        return {
            "brain_mask": brain_mask.astype(np.uint8),
            "anomaly_score": anomaly_score,
            "predicted_mask": predicted_mask,
        }

    return predicted_mask