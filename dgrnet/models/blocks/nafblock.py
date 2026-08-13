"""
NAFBlock -- the decoder building block.  Plan step A7.

Reproduced locally rather than imported from
`NTIRE_Raindrop_Clarity/stage2_Refiner/models/nafnet_refiner.py`, which does
exist and was verified working (67.89 M at width-64) earlier in this project.
A cross-Desktop sys.path import would make DGRNet depend on a sibling project's
directory layout; the plan's fallback ("recreate minimal working versions
locally inside dgrnet/models/blocks/") keeps this repository self-contained.
Structure is unchanged from that file, which itself follows
megvii-research/NAFNet.

    Chen et al., "Simple Baselines for Image Restoration", ECCV 2022.

Used in the DECODER only.  DHSA's sort/gather is memory-bound and slow;
attention earns its cost in the encoder, where the job is identifying
degradation, while the decoder is reconstruction -- NAFBlocks are ~25 % cheaper
in parameters and substantially faster in wall-clock there.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .htb import LayerNorm2d


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlock(nn.Module):
    """~7*C^2 parameters."""

    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2,
                 drop_out_rate: float = 0.0):
        super().__init__()
        dw = c * dw_expand
        self.conv1 = nn.Conv2d(c, dw, 1, 1, 0, bias=True)
        self.conv2 = nn.Conv2d(dw, dw, 3, 1, 1, groups=dw, bias=True)
        self.conv3 = nn.Conv2d(dw // 2, c, 1, 1, 0, bias=True)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                 nn.Conv2d(dw // 2, dw // 2, 1, 1, 0, bias=True))
        self.sg = SimpleGate()

        ffn = ffn_expand * c
        self.conv4 = nn.Conv2d(c, ffn, 1, 1, 0, bias=True)
        self.conv5 = nn.Conv2d(ffn // 2, c, 1, 1, 0, bias=True)

        self.norm1, self.norm2 = LayerNorm2d(c), LayerNorm2d(c)
        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0 else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0 else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        x = self.dropout1(x)
        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout2(x)
        return y + x * self.gamma
