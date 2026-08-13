"""
Paired geometric transforms.  Plan step A3.

STRICTLY GEOMETRIC.  Photometric jitter (brightness/contrast/colour) is
forbidden by spec §6: DHSA bins pixels by intensity, so perturbing illumination
statistics corrupts the very signal the architecture is built on.  There is no
code path here that can change a pixel's value -- only its position.
"""
from __future__ import annotations

import random
from typing import Dict, List

import torch
import torch.nn.functional as F

# every tensor in a sample that must receive the *same* geometric transform
SPATIAL_KEYS = ("x_tilde", "x0", "b0", "mask")


def safe_pad(x: torch.Tensor, pad, prefer: str = "reflect") -> torch.Tensor:
    """Pad with `prefer`, falling back to replicate when the padding is too big.

    torch's reflect mode requires pad < dim, so padding a 16 px tensor up to
    32 px raises.  Replicate has no such limit.  Reflect is preferred because it
    preserves local image statistics better; the fallback only triggers on
    degenerate cases (an image smaller than half the patch size).
    """
    left, right, top, bot = pad
    h, w = x.shape[-2:]
    if prefer == "reflect" and max(left, right) < w and max(top, bot) < h:
        return F.pad(x, pad, mode="reflect")
    return F.pad(x, pad, mode="replicate")


def paired_random_crop(t: Dict[str, torch.Tensor], size: int,
                       rng: random.Random | None = None) -> Dict[str, torch.Tensor]:
    """Identical crop window across every spatial tensor.  Pads first if the
    image is smaller than `size`."""
    rng = rng or random
    ref = t["x_tilde"]
    h, w = ref.shape[-2:]
    ph, pw = max(0, size - h), max(0, size - w)
    if ph or pw:
        t = {k: (safe_pad(v.unsqueeze(0), (0, pw, 0, ph)).squeeze(0)
                 if k in SPATIAL_KEYS else v) for k, v in t.items()}
        h, w = h + ph, w + pw
    top = rng.randint(0, h - size)
    left = rng.randint(0, w - size)
    return {k: (v[..., top:top + size, left:left + size] if k in SPATIAL_KEYS else v)
            for k, v in t.items()}


def paired_geometric(t: Dict[str, torch.Tensor],
                     rng: random.Random | None = None) -> Dict[str, torch.Tensor]:
    """Random element of the dihedral group D4: h-flip, v-flip, k*90 rotation.

    Same group the 8-fold TTA inverts at inference (spec §3 Stage 3), so train
    and test augmentation are consistent.
    """
    rng = rng or random
    hflip, vflip, k = rng.random() < 0.5, rng.random() < 0.5, rng.randint(0, 3)

    def apply(v: torch.Tensor) -> torch.Tensor:
        if hflip:
            v = torch.flip(v, [-1])
        if vflip:
            v = torch.flip(v, [-2])
        if k:
            v = torch.rot90(v, k, dims=(-2, -1))
        return v.contiguous()

    return {key: (apply(val) if key in SPATIAL_KEYS else val) for key, val in t.items()}


def pad_to_multiple(x: torch.Tensor, multiple: int = 32):
    """Reflect-pad to a multiple of `multiple`; returns (padded, (H, W)).

    Spec §1.2: the multiple is **32, not the usual 2^depth = 8**.  DHSA splits
    HW into B equal bins at every level, and at a multiple of 8 *no* bin count
    divides evenly at the latent level (measured: B in {} works).  At 32,
    B in {4, 8, 16} all work at all four levels, so sequence padding -- and the
    softmax([-inf,...]) = NaN path it drags in -- never arises.
    """
    h, w = x.shape[-2:]
    ph = (multiple - h % multiple) % multiple
    pw = (multiple - w % multiple) % multiple
    if ph or pw:
        x = safe_pad(x, (0, pw, 0, ph))
    return x, (h, w)


def unpad(x: torch.Tensor, hw) -> torch.Tensor:
    h, w = hw
    return x[..., :h, :w]


def collate(samples: List[Dict]) -> Dict:
    """Stack spatial tensors, keep metadata as lists."""
    out = {}
    for k in samples[0]:
        vals = [s[k] for s in samples]
        out[k] = torch.stack(vals) if torch.is_tensor(vals[0]) else vals
    return out
