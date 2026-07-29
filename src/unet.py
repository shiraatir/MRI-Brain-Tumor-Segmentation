# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
A compact 2D U-Net for binary whole-tumor segmentation.

Input:
    Four MRI channels with shape (B, 4, H, W)

Output:
    One logit map with shape (B, 1, H, W)

The model does not apply sigmoid internally. Sigmoid is applied only
when probabilities or binary predictions are required.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Two consecutive 3x3 convolution blocks.

    Each convolution is followed by group normalization
    and a ReLU activation.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()

        self.block = nn.Sequential(
        nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        ),
        nn.GroupNorm(
            num_groups=8,
            num_channels=out_channels,
        ),
        nn.ReLU(inplace=True),

        nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        ),
        nn.GroupNorm(
            num_groups=8,
            num_channels=out_channels,
        ),
        nn.ReLU(inplace=True),
    )

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> torch.Tensor:
        return self.block(inputs)


class DownBlock(nn.Module):
    """
    Downsampling block:
    max pooling followed by two convolutions.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()

        self.block = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            DoubleConv(
                in_channels=in_channels,
                out_channels=out_channels,
            ),
        )

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> torch.Tensor:
        return self.block(inputs)


class UpBlock(nn.Module):
    """
    Upsampling block with a skip connection.

    The decoder feature map is first upsampled. It is then
    concatenated with the corresponding encoder feature map.
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()

        self.upsample = nn.ConvTranspose2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=2,
            stride=2,
        )

        self.convolutions = DoubleConv(
            in_channels=(
                out_channels + skip_channels
            ),
            out_channels=out_channels,
        )

    def forward(
        self,
        decoder_features: torch.Tensor,
        encoder_features: torch.Tensor,
    ) -> torch.Tensor:
        decoder_features = self.upsample(
            decoder_features
        )

        # This is normally unnecessary for 240x240 inputs because
        # the dimensions divide evenly by 16. The interpolation
        # makes the implementation robust to other image sizes.
        if (
            decoder_features.shape[-2:]
            != encoder_features.shape[-2:]
        ):
            decoder_features = F.interpolate(
                decoder_features,
                size=encoder_features.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        combined_features = torch.cat(
            [
                encoder_features,
                decoder_features,
            ],
            dim=1,
        )

        return self.convolutions(
            combined_features
        )


class UNet2D(nn.Module):
    """
    Compact 2D U-Net for binary segmentation.

    Parameters
    ----------
    in_channels:
        Number of MRI input channels.

    out_channels:
        Number of output segmentation channels.
        For binary whole-tumor segmentation this is 1.

    base_channels:
        Number of feature maps in the first encoder level.
        Each following level doubles this number.
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 1,
        base_channels: int = 16,
    ) -> None:
        super().__init__()

        if in_channels <= 0:
            raise ValueError(
                "in_channels must be positive."
            )

        if out_channels <= 0:
            raise ValueError(
                "out_channels must be positive."
            )

        if base_channels <= 0:
            raise ValueError(
                "base_channels must be positive."
            )

        channels_1 = base_channels
        channels_2 = base_channels * 2
        channels_3 = base_channels * 4
        channels_4 = base_channels * 8
        channels_5 = base_channels * 16

        # Encoder
        self.encoder_1 = DoubleConv(
            in_channels=in_channels,
            out_channels=channels_1,
        )

        self.encoder_2 = DownBlock(
            in_channels=channels_1,
            out_channels=channels_2,
        )

        self.encoder_3 = DownBlock(
            in_channels=channels_2,
            out_channels=channels_3,
        )

        self.encoder_4 = DownBlock(
            in_channels=channels_3,
            out_channels=channels_4,
        )

        # Bottleneck
        self.bottleneck = DownBlock(
            in_channels=channels_4,
            out_channels=channels_5,
        )

        # Decoder
        self.decoder_4 = UpBlock(
            in_channels=channels_5,
            skip_channels=channels_4,
            out_channels=channels_4,
        )

        self.decoder_3 = UpBlock(
            in_channels=channels_4,
            skip_channels=channels_3,
            out_channels=channels_3,
        )

        self.decoder_2 = UpBlock(
            in_channels=channels_3,
            skip_channels=channels_2,
            out_channels=channels_2,
        )

        self.decoder_1 = UpBlock(
            in_channels=channels_2,
            skip_channels=channels_1,
            out_channels=channels_1,
        )

        self.output_layer = nn.Conv2d(
            in_channels=channels_1,
            out_channels=out_channels,
            kernel_size=1,
        )

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> torch.Tensor:
        if inputs.ndim != 4:
            raise ValueError(
                "Expected input shape (B, C, H, W), "
                f"but received {tuple(inputs.shape)}."
            )

        if inputs.shape[1] != 4:
            raise ValueError(
                "Expected four MRI channels, "
                f"but received {inputs.shape[1]}."
            )

        encoder_1 = self.encoder_1(inputs)
        encoder_2 = self.encoder_2(encoder_1)
        encoder_3 = self.encoder_3(encoder_2)
        encoder_4 = self.encoder_4(encoder_3)

        bottleneck = self.bottleneck(
            encoder_4
        )

        decoder_4 = self.decoder_4(
            decoder_features=bottleneck,
            encoder_features=encoder_4,
        )

        decoder_3 = self.decoder_3(
            decoder_features=decoder_4,
            encoder_features=encoder_3,
        )

        decoder_2 = self.decoder_2(
            decoder_features=decoder_3,
            encoder_features=encoder_2,
        )

        decoder_1 = self.decoder_1(
            decoder_features=decoder_2,
            encoder_features=encoder_1,
        )

        logits = self.output_layer(
            decoder_1
        )

        return logits