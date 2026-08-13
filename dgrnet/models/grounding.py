"""
Phi_M -- the degradation grounding branch.  Plan step A4, spec §1.3.

Predicts a soft raindrop-occupancy map M in [0,1]^(1,H,W) AND exposes its
multi-scale decoder features as the shared conditioning trunk for SFT (spec
§1.4).  Those two jobs are why this module returns a dict rather than a tensor.

Resolution contract (spec §1.4) -- the trunk features must land EXACTLY on the
backbone's four levels, with no interpolation anywhere in the SFT path::

    backbone level 1  (H)     <- P_full     16 ch   (post pixel-shuffle refine)
    backbone level 2  (H/2)   <- P_half     16 ch   (decoder c1)
    backbone level 3  (H/4)   <- P_quarter  32 ch   (decoder c2)
    backbone latent   (H/8)   <- P_eighth   64 ch   (encoder e3)

The body runs at HALF resolution and finishes with a *learned* pixel-shuffle
upsample plus one full-res refinement conv.  Running the whole branch at full
resolution would cost ~2.6 GFLOPs at 256^2 -- about 20 % of the entire backbone,
because a network that never downsamples is expensive regardless of how few
parameters it has.  Bilinearly upsampling a half-res mask instead would smear
2-5 px raindrops into blobs and corrupt both the level-1 SFT and the output
gate at exactly the boundaries that matter.  This costs ~0.3 GFLOPs.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


def _gn(c: int) -> nn.GroupNorm:
    """GroupNorm, never BatchNorm.

    Stage-2 runs at micro-batch 1 (spec §3), where BatchNorm's per-batch
    statistics are computed from a single sample and its train/eval behaviour
    diverges.  GroupNorm is batch-size independent.
    """
    return nn.GroupNorm(num_groups=min(8, c), num_channels=c)


def _blk(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, 1, 1), _gn(cout), nn.SiLU(inplace=True))


class GroundingUNet(nn.Module):
    """~0.15 M parameters.  Returns dict(mask, P_full, P_half, P_quarter, P_eighth)."""

    def __init__(self, in_ch: int = 3, w: int = 16):
        super().__init__()
        w2, w4 = w * 2, w * 4                       # 16 / 32 / 64

        # H -> H/2 : the branch never processes at full resolution except the
        # final refinement conv.
        self.stem = nn.Sequential(nn.Conv2d(in_ch, w, 3, 2, 1), _gn(w), nn.SiLU(inplace=True))

        self.e1 = nn.Sequential(_blk(w, w), _blk(w, w))            # H/2 , 16
        self.d1 = nn.Conv2d(w, w2, 2, 2)                           # -> H/4
        self.e2 = nn.Sequential(_blk(w2, w2), _blk(w2, w2))        # H/4 , 32
        self.d2 = nn.Conv2d(w2, w4, 2, 2)                          # -> H/8
        self.e3 = nn.Sequential(_blk(w4, w4), _blk(w4, w4))        # H/8 , 64

        self.u2 = nn.Sequential(nn.Conv2d(w4, w2 * 4, 1), nn.PixelShuffle(2))   # H/8 -> H/4
        self.c2 = nn.Sequential(_blk(w2 * 2, w2), _blk(w2, w2))    # H/4 , 32
        self.u1 = nn.Sequential(nn.Conv2d(w2, w * 4, 1), nn.PixelShuffle(2))    # H/4 -> H/2
        self.c1 = nn.Sequential(_blk(w * 2, w), _blk(w, w))        # H/2 , 16

        # learned upsample back to full resolution -- NOT bilinear
        self.up_full = nn.Sequential(nn.Conv2d(w, w * 4, 1), nn.PixelShuffle(2))
        self.refine = nn.Sequential(nn.Conv2d(w, w, 3, 1, 1), nn.SiLU(inplace=True))
        self.head = nn.Conv2d(w, 1, 1)

        # channel widths of the trunk taps, consumed by SFT (spec §1.4 table)
        self.trunk_ch = {"full": w, "half": w, "quarter": w2, "eighth": w4}

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # H and W must already be multiples of 32 (spec §1.2) so every division
        # below is exact and the trunk lands on the backbone's levels.
        s = self.stem(x)                    # H/2
        e1 = self.e1(s)                     # H/2 , 16
        e2 = self.e2(self.d1(e1))           # H/4 , 32
        e3 = self.e3(self.d2(e2))           # H/8 , 64   <- P_eighth

        d2 = self.c2(torch.cat([self.u2(e3), e2], 1))   # H/4 , 32   <- P_quarter
        d1 = self.c1(torch.cat([self.u1(d2), e1], 1))   # H/2 , 16   <- P_half

        full = self.refine(self.up_full(d1))            # H   , 16   <- P_full
        mask = torch.sigmoid(self.head(full))           # H   , 1

        return {"mask": mask, "P_full": full, "P_half": d1,
                "P_quarter": d2, "P_eighth": e3}
