"""
Spatial Feature Transform conditioning.  Plan step A6, spec §1.4.

    P_l      = Phi_M trunk feature at the resolution of backbone level l
    g, b     = Conv1x1(P_l)            -> 2C, split
    F_l     <- g * F_l + b

WHY A SINGLE 1x1 AND NOT A CONDITION NETWORK PER LEVEL.  The obvious design --
Conv3x3(1 -> C) -> LeakyReLU -> Conv3x3(C -> 2C) applied to the scalar mask --
was specced as "negligible, ~0.05 M" and actually costs **2.482 M**, because a
3x3 convolution from C to 2C is 18*C^2 parameters, not 2*C^2.  At the latent
level (C=288) that single layer is 1.49 M -- larger than the entire grounding
U-Net, spent on a conditioning mechanism.  Measured, not estimated.

Tapping Phi_M's existing multi-scale features instead costs **0.064 M** and is
better on three counts: the trunk features carry strictly more information than
the 1-channel mask Phi_M emits; the trunk is already nonlinear, so a single 1x1
head is non-degenerate (no stacked-linear-conv problem); and there is one
conditioning pathway to debug instead of seven.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SFT(nn.Module):
    """One injection point.  `cond_ch` is the width of the Phi_M trunk tap."""

    def __init__(self, cond_ch: int, feat_ch: int):
        super().__init__()
        self.feat_ch = feat_ch
        self.to_gb = nn.Conv2d(cond_ch, feat_ch * 2, 1)
        # gamma ~ 1, beta ~ 0 at init => SFT starts as the identity, so adding it
        # cannot destabilise a backbone that trains fine without it.
        nn.init.zeros_(self.to_gb.weight)
        with torch.no_grad():
            self.to_gb.bias[:feat_ch].fill_(1.0)      # gamma
            self.to_gb.bias[feat_ch:].zero_()         # beta

    def forward(self, feat: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # Spec §1.4 / plan §4.2: alignment is an ASSERTION, never an
        # interpolation.  A mismatch means the input was padded to the wrong
        # multiple -- fix that, not the symptom.  Silencing this with
        # F.interpolate blurs the conditioning signal and raises no error.
        assert cond.shape[-2:] == feat.shape[-2:], (
            f"SFT resolution mismatch: cond {tuple(cond.shape[-2:])} vs feat "
            f"{tuple(feat.shape[-2:])}. Pad the input to a multiple of 32; do "
            f"NOT add an interpolate here.")
        gamma, beta = self.to_gb(cond).chunk(2, dim=1)
        return gamma * feat + beta


class AdaptiveGate(nn.Module):
    """Per-pixel blend between the input and the restored output.  Spec §1.5.

        G = sigmoid( Conv3x3( [M, F_dec] ) )
        D = x~ * (1 - G) + T * G

    ONE convolution, not two.  Conv3x3(Conv3x3(.)) with no interleaved
    nonlinearity is mathematically a single 5x5 convolution -- the extra layer
    buys parameters and FLOPs and no expressive power.  A single 3x3 suffices
    because both inputs already carry wide spatial context (M from a full U-Net,
    F_dec from the entire backbone).

    Why this is not MSANet's hard mask gate.  D = x~*(1-M) + T*M copies
    non-raindrop pixels straight through, which is right for BACKGROUND-focused
    images and wrong for RAINDROP-focused ones, where the whole background is
    defocused and those "clean" pixels still need deblurring -- it would
    preserve the blur on 8,444 of 15,186 samples.  A learned gate seeded by the
    mask learns G -> M for background-focused inputs and G -> 1 everywhere for
    raindrop-focused ones, with no classifier.
    """

    def __init__(self, feat_ch: int, init_gate: float = 0.6):
        super().__init__()
        self.conv = nn.Conv2d(feat_ch + 1, 1, 3, 1, 1)
        # sigma^-1(0.6) = ln(0.6/0.4) = 0.405465...
        # Zero weights + this bias => G == 0.600 EXACTLY everywhere at step 0.
        # dL/dW = dL/dG * sigma'(z) * input, and the concatenated input is
        # non-zero, so the weights learn from the very first step while both the
        # x~ path (0.40) and the T path (0.60) receive gradient.
        # Do NOT approximate by setting the bias to 0.6: sigmoid(0.6) = 0.646,
        # which biases toward the restored path before anything is learned.
        logit = float(torch.log(torch.tensor(init_gate / (1.0 - init_gate))))
        nn.init.zeros_(self.conv.weight)
        nn.init.constant_(self.conv.bias, logit)

    def forward(self, x_in: torch.Tensor, restored: torch.Tensor,
                mask: torch.Tensor, feat: torch.Tensor):
        g = torch.sigmoid(self.conv(torch.cat([mask, feat], dim=1)))
        return x_in * (1.0 - g) + restored * g, g
