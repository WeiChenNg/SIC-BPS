"""Illumination Estimator (IE) — lightweight CNN that produces an illumination map.

Inspired by Retinexformer's IE: a few conv layers producing L ∈ [0, 1].
~0.2M parameters.
"""

import torch
import torch.nn as nn


class IlluminationEstimator(nn.Module):
    """Lightweight CNN producing a single-channel illumination map.

    Architecture: Conv3x3(3→32) → ReLU → Conv3x3(32→32) → ReLU
                → Conv3x3(32→32) → ReLU → Conv3x3(32→1) → Sigmoid
    """

    def __init__(self, in_channels=3, mid_channels=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 1, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) low-light input image in [0, 1]
        Returns:
            illum_map: (B, 1, H, W) illumination map in [0, 1]
        """
        return self.net(x)
