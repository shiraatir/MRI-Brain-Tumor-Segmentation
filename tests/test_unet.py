# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Tests for the 2D U-Net segmentation model.
"""

import torch
import torch.nn.functional as F

from src.unet import UNet2D


def main() -> None:
    torch.manual_seed(42)

    model = UNet2D(
        in_channels=4,
        out_channels=1,
        base_channels=16,
    )

    number_of_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    number_of_trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("U-Net model")
    print("-----------")
    print(
        "Total parameters:",
        f"{number_of_parameters:,}",
    )
    print(
        "Trainable parameters:",
        f"{number_of_trainable_parameters:,}",
    )

    assert number_of_parameters > 0
    assert (
        number_of_trainable_parameters
        == number_of_parameters
    )

    # One artificial MRI slice:
    # batch size 1, four channels, 240x240.
    images = torch.randn(
        1,
        4,
        240,
        240,
        dtype=torch.float32,
    )

    targets = torch.randint(
        low=0,
        high=2,
        size=(1, 1, 240, 240),
    ).float()

    logits = model(images)

    print()
    print("Forward pass")
    print("------------")
    print(
        "Input shape:",
        tuple(images.shape),
    )
    print(
        "Output shape:",
        tuple(logits.shape),
    )
    print(
        "Output dtype:",
        logits.dtype,
    )
    print(
        "Output minimum:",
        float(logits.min()),
    )
    print(
        "Output maximum:",
        float(logits.max()),
    )

    assert logits.shape == (
        1,
        1,
        240,
        240,
    )

    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()

    # Basic backward-pass smoke test.
    loss = F.binary_cross_entropy_with_logits(
        logits,
        targets,
    )

    print()
    print("Backward pass")
    print("-------------")
    print(
        "Artificial BCE loss:",
        float(loss),
    )

    loss.backward()

    parameters_with_gradients = [
        parameter
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    assert parameters_with_gradients

    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in parameters_with_gradients
    )

    probabilities = torch.sigmoid(
        logits.detach()
    )

    predictions = (
        probabilities >= 0.5
    ).float()

    print(
        "Probability shape:",
        tuple(probabilities.shape),
    )
    print(
        "Prediction values:",
        torch.unique(predictions).tolist(),
    )

    assert probabilities.min() >= 0
    assert probabilities.max() <= 1

    assert set(
        torch.unique(predictions).tolist()
    ).issubset({0.0, 1.0})

    print()
    print(
        "U-Net forward and backward tests passed."
    )


if __name__ == "__main__":
    main()