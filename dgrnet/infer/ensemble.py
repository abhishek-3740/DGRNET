"""
Inference ensembling.  Plan step A11, spec §3 Stage 3.

8-fold geometric self-ensemble x multi-scale {1.0, 0.8, 1.2}, reduced by
MEDIAN rather than mean.

Why median: EntroVision found that mean over-blurs where clear and blurry
backgrounds coexist -- which is every raindrop-focused image in this dataset.

Why multi-scale: NUDT-Deeplter reached 31.9235 with a *stock* Restormer at
26.1 M / 140 GFLOPs using nothing but 1.0/0.8/1.2 test-time fusion -- above our
entire NTIRE 2026 pipeline at the same footprint.  It is the cheapest documented
gain available and costs no training.

The transform/inverse pair is the classic silent TTA failure: applying inverses
in the wrong ORDER still produces a plausible image.  V10 pins it by wrapping an
identity model, which must return the input exactly.
"""
from __future__ import annotations

from typing import Callable, List

import torch
import torch.nn.functional as F

from ..data.transforms import pad_to_multiple, unpad


def _fwd(x: torch.Tensor, k: int) -> torch.Tensor:
    """Element k of the dihedral group D4 (same enumeration as the working
    NTIRE `generate_TTA.py`)."""
    if k >= 4:
        x = x.transpose(2, 3)
    if k % 4 >= 2:
        x = torch.flip(x, [2])
    if k % 2 == 1:
        x = torch.flip(x, [3])
    return x


def _inv(x: torch.Tensor, k: int) -> torch.Tensor:
    """Strict reverse order of _fwd.  Reversing the order is the bug."""
    if k % 2 == 1:
        x = torch.flip(x, [3])
    if k % 4 >= 2:
        x = torch.flip(x, [2])
    if k >= 4:
        x = x.transpose(2, 3)
    return x


@torch.no_grad()
def geometric_tta(model_fn: Callable[[torch.Tensor], torch.Tensor],
                  x: torch.Tensor, reduce: str = "median") -> torch.Tensor:
    preds = [_inv(model_fn(_fwd(x, k)), k) for k in range(8)]
    stack = torch.stack(preds, 0)
    return stack.median(0).values if reduce == "median" else stack.mean(0)


@torch.no_grad()
def multi_scale(model_fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor,
                scales: List[float] = (1.0, 0.8, 1.2), reduce: str = "median",
                tta: bool = True) -> torch.Tensor:
    h, w = x.shape[-2:]
    preds = []
    for s in scales:
        if s == 1.0:
            xs = x
        else:
            nh = max(32, int(round(h * s / 32)) * 32)
            nw = max(32, int(round(w * s / 32)) * 32)
            xs = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False)
        y = geometric_tta(model_fn, xs, reduce) if tta else model_fn(xs)
        if y.shape[-2:] != (h, w):
            y = F.interpolate(y, size=(h, w), mode="bicubic", align_corners=False)
        preds.append(y)
    stack = torch.stack(preds, 0)
    return stack.median(0).values if reduce == "median" else stack.mean(0)


@torch.no_grad()
def predict(model, x: torch.Tensor, tta: bool = True, scales=(1.0, 0.8, 1.2),
            reduce: str = "median", key: str = "out") -> torch.Tensor:
    """Full inference path, including the pad-to-32 the backbone requires."""
    was_training = model.training
    model.eval()
    xp, hw = pad_to_multiple(x, 32)

    def fn(t):
        return model(t)[key]

    y = multi_scale(fn, xp, scales, reduce, tta) if (tta or len(scales) > 1) else fn(xp)
    if was_training:
        model.train()
    return unpad(y, hw).clamp(0, 1)
