# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Tests for the PyTorch BraTS slice dataset.
"""

import torch
from torch.utils.data import DataLoader

from src.dataset import BraTSSliceDataset


def main() -> None:
    train_dataset = BraTSSliceDataset(
        split="train",
        tumor_only=False,
    )

    validation_dataset = BraTSSliceDataset(
        split="validation",
        tumor_only=False,
    )

    test_dataset = BraTSSliceDataset(
        split="test",
        tumor_only=False,
    )

    print("Dataset sizes")
    print("-------------")
    print("Train:", len(train_dataset))
    print("Validation:", len(validation_dataset))
    print("Test:", len(test_dataset))

    assert len(train_dataset) == 39990
    assert len(validation_dataset) == 8525
    assert len(test_dataset) == 8680

    sample = train_dataset[0]

    image = sample["image"]
    mask = sample["mask"]

    print()
    print("Single sample")
    print("-------------")
    print("Image shape:", tuple(image.shape))
    print("Mask shape:", tuple(mask.shape))
    print("Image dtype:", image.dtype)
    print("Mask dtype:", mask.dtype)
    print("Volume ID:", sample["volume_id"])
    print("Slice ID:", sample["slice_id"])
    print("Mask values:", torch.unique(mask).tolist())

    assert image.shape == (4, 240, 240)
    assert mask.shape == (1, 240, 240)

    assert image.dtype == torch.float32
    assert mask.dtype == torch.float32

    assert torch.isfinite(image).all()
    assert torch.isfinite(mask).all()

    unique_mask_values = set(
        torch.unique(mask).tolist()
    )

    assert unique_mask_values.issubset(
        {0.0, 1.0}
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    batch = next(
        iter(train_loader)
    )

    batch_images = batch["image"]
    batch_masks = batch["mask"]

    print()
    print("DataLoader batch")
    print("----------------")
    print(
        "Batch image shape:",
        tuple(batch_images.shape),
    )
    print(
        "Batch mask shape:",
        tuple(batch_masks.shape),
    )
    print(
        "Batch volume IDs:",
        batch["volume_id"].tolist(),
    )
    print(
        "Batch slice IDs:",
        batch["slice_id"].tolist(),
    )

    assert batch_images.shape == (
        4,
        4,
        240,
        240,
    )

    assert batch_masks.shape == (
        4,
        1,
        240,
        240,
    )

    print()
    print("PyTorch dataset test passed.")


if __name__ == "__main__":
    main()