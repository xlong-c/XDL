"""Compact U-Net for binary/multi-class segmentation (registered as ``UNet``)."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


def _double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """4 层下采样 + 跳连解码的紧凑 U-Net.

    Args:
        in_channels: 输入通道数.
        num_classes: 输出 logits 通道数 (二分割用 2, 配 CrossEntropy).
        base_dim: 首层通道数, 逐层翻倍.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        base_dim: int = 32,
    ) -> None:
        super().__init__()
        dims: List[int] = [base_dim * (2**i) for i in range(4)]
        self.encoders = nn.ModuleList()
        previous = int(in_channels)
        for dim in dims:
            self.encoders.append(_double_conv(previous, dim))
            previous = dim
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _double_conv(dims[-1], dims[-1] * 2)
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        previous = dims[-1] * 2
        for dim in reversed(dims):
            self.upconvs.append(
                nn.ConvTranspose2d(previous, dim, kernel_size=2, stride=2)
            )
            self.decoders.append(_double_conv(dim * 2, dim))
            previous = dim
        self.head = nn.Conv2d(dims[0], int(num_classes), kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: List[torch.Tensor] = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for upconv, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = upconv(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(
                    x, size=skip.shape[2:], mode="bilinear", align_corners=False
                )
            x = decoder(torch.cat([skip, x], dim=1))
        return self.head(x)
