"""
DGRNet loss terms.  Spec: ARCHITECTURE_SPEC.md §2.

Every term takes (pred, target) in [0,1], shape (B,3,H,W) unless noted, and
returns a scalar.  No term may return NaN/Inf on well-formed input.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
_LUMA = (0.299, 0.587, 0.114)


def rgb_to_luma(x: torch.Tensor) -> torch.Tensor:
    """(B,3,H,W) -> (B,1,H,W).  Matches the Y-channel convention used by the
    challenge metric and by stage2_Refiner/losses/edge_loss.py."""
    r, g, b = _LUMA
    return r * x[:, 0:1] + g * x[:, 1:2] + b * x[:, 2:3]


def _gaussian_kernel1d(ksize: int, sigma: float, device, dtype) -> torch.Tensor:
    half = (ksize - 1) / 2.0
    coords = torch.arange(ksize, device=device, dtype=dtype) - half
    k = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def gaussian_blur(x: torch.Tensor, ksize: int = 3, sigma: float = 1.0) -> torch.Tensor:
    """Separable Gaussian blur, reflect-padded, channel-wise."""
    c = x.shape[1]
    k = _gaussian_kernel1d(ksize, sigma, x.device, x.dtype)
    pad = ksize // 2
    kx = k.view(1, 1, 1, ksize).expand(c, 1, 1, ksize)
    ky = k.view(1, 1, ksize, 1).expand(c, 1, ksize, 1)
    x = F.pad(x, (pad, pad, 0, 0), mode="reflect")
    x = F.conv2d(x, kx, groups=c)
    x = F.pad(x, (0, 0, pad, pad), mode="reflect")
    x = F.conv2d(x, ky, groups=c)
    return x


# --------------------------------------------------------------------------
# phi_1 : fidelity
# --------------------------------------------------------------------------
class CharbonnierLoss(nn.Module):
    """L_char = mean( sqrt( (x-y)^2 + eps^2 ) ).  Spec §2, eps = 1e-3."""

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps2 = eps * eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.sqrt(diff * diff + self.eps2).mean()


class LoGLoss(nn.Module):
    """Laplacian-of-Gaussian edge loss.

    Spec §2: a *raw* Laplacian is a second-order operator that amplifies night
    sensor noise, which (a) pushes the network to smooth real detail chasing an
    irreducible residual and (b) makes the term's magnitude scale with local
    high-frequency energy, silently turning it into a day/night-imbalanced loss.
    A sigma=1.0 Gaussian pre-smooth isolates structural edges from sensor noise.
    """

    def __init__(self, ksize: int = 3, sigma: float = 1.0, eps: float = 1e-3,
                 on_luma: bool = True):
        super().__init__()
        self.ksize, self.sigma, self.on_luma = ksize, sigma, on_luma
        self.char = CharbonnierLoss(eps)
        # Create kernel on CPU, it will be moved dynamically in forward()
        lap = torch.tensor([[0.0, 1.0, 0.0],
                            [1.0, -4.0, 1.0],
                            [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
        self.register_buffer("lap", lap)

    def _log(self, x: torch.Tensor) -> torch.Tensor:
        if self.on_luma:
            x = rgb_to_luma(x)
        x = gaussian_blur(x, self.ksize, self.sigma)
        c = x.shape[1]
        # DYNAMIC DEVICE MATCHING: ensures weight is always on same device as input
        w = self.lap.to(device=x.device, dtype=x.dtype).expand(c, 1, 3, 3)
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), w, groups=c)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.char(self._log(pred), self._log(target))


# --------------------------------------------------------------------------
# phi_2 : structure & spectrum
# --------------------------------------------------------------------------
class FFTLoss(nn.Module):
    """Multi-scale L1 between the 2-D DFTs of prediction and target.

    Spec §2: a frequency term is standard practice in this benchmark (NTIRE 2026
    ranks 6, 7, 17) and our previous recipe had none.

    norm="ortho" is deliberate and load-bearing.  Measured across resolutions::

        64px   ortho=0.229   unnormalised=14.66
        128px  ortho=0.230   unnormalised=29.38
        256px  ortho=0.231   unnormalised=59.09

    An unnormalised DFT scales with N, so the Stage-1 curriculum (128 -> 192 ->
    256, spec §3) would silently double the *effective* FFT weight between
    phases while the config still said 0.01.  Orthonormal scaling makes the term
    resolution-invariant, which is what a curriculum needs.  The cost is that
    the term is numerically small; if B4 ablation shows it under-contributing,
    raise the weight in the config -- do not change the normalisation.
    """

    def __init__(self, scales: int = 3):
        super().__init__()
        self.scales = scales

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = pred.new_zeros(())
        p, t = pred, target
        for i in range(self.scales):
            # rfft2 in fp32: half precision fft is not supported on all backends
            fp = torch.fft.rfft2(p.float(), norm="ortho")
            ft = torch.fft.rfft2(t.float(), norm="ortho")
            loss = loss + (torch.view_as_real(fp) - torch.view_as_real(ft)).abs().mean()
            if i < self.scales - 1:
                if min(p.shape[-2:]) < 4:
                    break
                p = F.avg_pool2d(p, 2)
                t = F.avg_pool2d(t, 2)
        return loss / self.scales


class MSSSIMLoss(nn.Module):
    """1 - MS-SSIM.  Implemented locally: pytorch_msssim is not installed in this
    environment (IMPLEMENTATION_PLAN.md §0.1) and one fewer dependency is cheaper
    than pinning one.  Windowing follows the standard Gaussian-kernel SSIM, same
    convention as basicsr/metrics/psnr_ssim.py.

    Falls back to single-scale SSIM when the input is too small for the full
    5-level pyramid, so 64 px test fixtures do not crash.
    """

    _W = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)

    def __init__(self, ksize: int = 11, sigma: float = 1.5,
                 data_range: float = 1.0, levels: int = 5):
        super().__init__()
        self.ksize, self.sigma, self.dr = ksize, sigma, data_range
        self.register_buffer("w", torch.tensor(self._W[:levels]))
        self.levels = levels

    def _ssim(self, x: torch.Tensor, y: torch.Tensor):
        c = x.shape[1]
        k = _gaussian_kernel1d(self.ksize, self.sigma, x.device, x.dtype)
        win = (k[:, None] @ k[None, :]).view(1, 1, self.ksize, self.ksize)
        win = win.expand(c, 1, self.ksize, self.ksize)
        pad = self.ksize // 2

        def flt(z):
            return F.conv2d(F.pad(z, (pad,) * 4, mode="reflect"), win, groups=c)

        mx, my = flt(x), flt(y)
        mx2, my2, mxy = mx * mx, my * my, mx * my
        sx = flt(x * x) - mx2
        sy = flt(y * y) - my2
        sxy = flt(x * y) - mxy
        c1 = (0.01 * self.dr) ** 2
        c2 = (0.03 * self.dr) ** 2
        cs = (2 * sxy + c2) / (sx + sy + c2)
        ssim = ((2 * mxy + c1) / (mx2 + my2 + c1)) * cs
        return ssim.mean(), cs.mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # how many levels does this resolution actually support?
        smallest = min(pred.shape[-2:])
        max_lv = 1
        while max_lv < self.levels and (smallest >> max_lv) >= self.ksize:
            max_lv += 1

        mcs, x, y = [], pred, target
        for i in range(max_lv):
            ssim, cs = self._ssim(x, y)
            if i < max_lv - 1:
                mcs.append(torch.relu(cs))
                x, y = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)
        w = self.w[:max_lv].to(pred.device, pred.dtype)
        w = w / w.sum()
        out = torch.relu(ssim) ** w[-1]
        for i, cs in enumerate(mcs):
            out = out * (cs ** w[i])
        return 1.0 - out


# --------------------------------------------------------------------------
# phi_3 : perception
# --------------------------------------------------------------------------
class PearsonLoss(nn.Module):
    """1 - Pearson correlation, per-image then averaged.

    Histoformer's correlation loss: pixel-wise losses "neglect linear
    association and correlation between output and ground-truth"; this enforces
    that recovered pixels follow the same intensity ordering as the target.
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        b = pred.shape[0]
        p = pred.reshape(b, -1).float()
        t = target.reshape(b, -1).float()
        p = p - p.mean(1, keepdim=True)
        t = t - t.mean(1, keepdim=True)
        num = (p * t).sum(1)
        den = p.norm(dim=1) * t.norm(dim=1) + self.eps
        return (1.0 - num / den).mean()


# --------------------------------------------------------------------------
# mask supervision
# --------------------------------------------------------------------------
def soft_dice(pred: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Soft Dice on *continuous* [0,1] targets.

    Spec §2: an earlier draft binarised the target as (m > 0.1).  That is unsafe
    because m is max-normalised per image, so a fixed cutoff means different
    physical things across images -- a frame with one specular-bright drop
    compresses its real drops below the cutoff, while a dense frame pushes
    background noise above it.  Soft Dice needs no cutoff.

    Returns the Dice *coefficient* (higher is better); the loss is 1 - this.
    """
    b = pred.shape[0]
    p = pred.reshape(b, -1)
    t = target.reshape(b, -1)
    inter = (p * t).sum(1)
    return ((2 * inter + eps) / (p.sum(1) + t.sum(1) + eps)).mean()


class MaskLoss(nn.Module):
    """BCE + (1 - SoftDice).  BCE is kept alongside Dice because Dice
    counteracts the foreground/background imbalance (drops are a small pixel
    fraction) that BCE alone handles poorly."""

    def __init__(self, dice_eps: float = 1.0):
        super().__init__()
        self.dice_eps = dice_eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Disable autocast (AMP) for BCE to prevent fp16 instability crash
        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred = pred.float().clamp(1e-6, 1 - 1e-6)
            target = target.float().clamp(0, 1)
            
            # Manual BCE is NaN-safe: it allows GradScaler to catch NaNs 
            # and skip the batch, instead of throwing a CUDA device-side assert.
            bce = - (target * torch.log(pred) + (1 - target) * torch.log(1 - pred)).mean()
            dice = soft_dice(pred, target, self.dice_eps)
        return bce + (1.0 - dice)

__all__ = [
    "CharbonnierLoss", "LoGLoss", "FFTLoss", "MSSSIMLoss", "PearsonLoss",
    "MaskLoss", "soft_dice", "gaussian_blur", "rgb_to_luma",
]