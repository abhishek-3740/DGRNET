"""
Challenge-protocol metrics.  Plan step A10.

    Score = PSNR(Y) + 10 * SSIM(Y) - 5 * LPIPS

NOTE ON THE FORMULA.  Both NTIRE reports *state*
``Score = 10*PSNR + 10*SSIM - 5*LPIPS``, but that yields ~264 for a 25.8 dB
entry, not the ~31.7 printed in their own table.  Fitting against the published
leaderboard, the expression above reproduces every row to four decimals::

    AIIA-Lab  28.3392 + 8.265 - 1.366 = 35.238   (official 35.2378)
    BUU_CV    28.1469 + 8.222 - 1.333 = 35.036   (official 35.0360)
    Rain-SVNIT 25.8245 + 7.638 - 1.812 = 31.651  (official 31.6514)

Marginal value: +1 dB PSNR = +1.00 pt, +0.01 SSIM = +0.10, -0.05 LPIPS = +0.25.
PSNR is 70 % of the gap from rank 14 to rank 1 -- which is why the loss weights
and the whole design lean on fidelity.

PSNR/SSIM are computed on the Y channel after RGB->YCbCr (BT.601 studio swing,
the MATLAB/basicsr convention).  LPIPS uses AlexNet on pixels normalised to
[-1, 1], per the challenge protocol.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F


def rgb_to_y(x: torch.Tensor) -> torch.Tensor:
    """(B,3,H,W) in [0,1] -> (B,1,H,W) luma in [16/255, 235/255]."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return (16.0 + 65.481 * r + 128.553 * g + 24.966 * b) / 255.0


def psnr_y(pred: torch.Tensor, target: torch.Tensor, crop_border: int = 0) -> float:
    p, t = rgb_to_y(pred.clamp(0, 1)), rgb_to_y(target.clamp(0, 1))
    if crop_border:
        p = p[..., crop_border:-crop_border, crop_border:-crop_border]
        t = t[..., crop_border:-crop_border, crop_border:-crop_border]
    mse = torch.mean((p - t) ** 2, dim=[1, 2, 3]).clamp_min(1e-12)
    return float(torch.mean(10 * torch.log10(1.0 / mse)))


def _ssim_map(x: torch.Tensor, y: torch.Tensor, data_range: float = 1.0,
              ksize: int = 11, sigma: float = 1.5) -> torch.Tensor:
    c = x.shape[1]
    half = (ksize - 1) / 2.0
    coords = torch.arange(ksize, device=x.device, dtype=x.dtype) - half
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    win = (g[:, None] @ g[None, :]).view(1, 1, ksize, ksize).expand(c, 1, ksize, ksize)

    def flt(z):
        return F.conv2d(z, win, groups=c)          # 'valid', as MATLAB does

    mx, my = flt(x), flt(y)
    mx2, my2, mxy = mx * mx, my * my, mx * my
    sx, sy = flt(x * x) - mx2, flt(y * y) - my2
    sxy = flt(x * y) - mxy
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    return ((2 * mxy + c1) * (2 * sxy + c2)) / ((mx2 + my2 + c1) * (sx + sy + c2))


def ssim_y(pred: torch.Tensor, target: torch.Tensor, crop_border: int = 0) -> float:
    p, t = rgb_to_y(pred.clamp(0, 1)), rgb_to_y(target.clamp(0, 1))
    if crop_border:
        p = p[..., crop_border:-crop_border, crop_border:-crop_border]
        t = t[..., crop_border:-crop_border, crop_border:-crop_border]
    return float(_ssim_map(p, t).mean())


class LPIPSMetric:
    """Lazy AlexNet LPIPS; the package fetches weights on first construction."""

    def __init__(self, device="cpu"):
        self.device, self._net = device, None

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        if self._net is None:
            import lpips
            self._net = lpips.LPIPS(net="alex", verbose=False).to(self.device)
            for p in self._net.parameters():
                p.requires_grad_(False)
        with torch.no_grad():
            d = self._net(pred.clamp(0, 1) * 2 - 1, target.clamp(0, 1) * 2 - 1)
        return float(d.mean())


def mask_iou_counts(pred: torch.Tensor, target: torch.Tensor,
                    threshold: float = 0.5):
    """Intersection and union COUNTS for a soft mask pair, thresholded.

    Returns raw counts rather than a ratio so a caller can aggregate correctly
    over a dataset.  Averaging per-image IoU is not the same number as
    (sum intersection / sum union), and on this data the difference is large:
    a frame with almost no drops has a tiny union, so one noisy pixel swings its
    per-image IoU wildly and then gets the same weight as a frame full of drops.
    Gate 0 is read off the aggregate; the per-image mean is reported alongside
    because it is the one that exposes a few catastrophic frames hiding inside a
    healthy average.

    Empty-union frames (no drops predicted, none present) are counted as a
    correct agreement by the caller, not silently dropped.
    """
    p = (pred >= threshold)
    t = (target >= threshold)
    inter = (p & t).flatten(1).sum(1)
    union = (p | t).flatten(1).sum(1)
    return inter, union


def mask_iou(pred: torch.Tensor, target: torch.Tensor,
             threshold: float = 0.5) -> float:
    """Aggregate IoU over the batch.  Union of 0 (nothing anywhere) -> 1.0."""
    inter, union = mask_iou_counts(pred, target, threshold)
    i, u = float(inter.sum()), float(union.sum())
    return 1.0 if u == 0 else i / u


def challenge_score(psnr: float, ssim: float, lpips: float) -> float:
    """The fitted formula.  See module docstring."""
    return psnr + 10.0 * ssim - 5.0 * lpips


def evaluate(pred: torch.Tensor, target: torch.Tensor,
             lpips_metric: Optional[LPIPSMetric] = None) -> Dict[str, float]:
    p = psnr_y(pred, target)
    s = ssim_y(pred, target)
    l = lpips_metric(pred, target) if lpips_metric is not None else 0.0
    return {"psnr": p, "ssim": s, "lpips": l, "score": challenge_score(p, s, l)}
