"""
Synthetic Raindrop-Clarity-shaped fixtures.  Plan step A2.

The real dataset is not on this machine (plan §0.1), so every Phase-A test runs
against these.  They reproduce the *structure* of Raindrop Clarity, not its
appearance:

  * degradation model (spec §1.3):   x~ = (1 - M) * x0 + D
  * the triplet/pair distinction:
        background-focused PAIR    -> x0 == b0   (sharp background, blurry drops)
        raindrop-focused  TRIPLET  -> x0 != b0   (sharp drops, defocused background)
  * four native categories: {day,night} x {bg_focus,rd_focus}
  * scene structure: a stationary camera, so frames in a scene share a
    pixel-identical background while raindrops move between frames.  This is
    what Stage-3 median fusion exploits, and what V11 tests.

IMPORTANT: fixtures prove *correctness*, never accuracy (plan §5).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
import torch.nn.functional as F

# Single source of truth for the floor (raindrop_clarity imports fixtures only
# inside a function body, so this direction of the dependency has no cycle).
from .raindrop_clarity import MASK_FLOOR

CATEGORIES = ("day_bg_focus", "day_rd_focus", "night_bg_focus", "night_rd_focus")


@dataclass
class Sample:
    """One dataset item.  Tensors are (3,H,W) float32 in [0,1], mask is (1,H,W)."""
    x_tilde: torch.Tensor      # raindrop-degraded input
    x0: torch.Tensor           # drops removed, background still defocused
    b0: torch.Tensor           # clean sharp background  (the final target)
    mask: torch.Tensor         # normalised |x~ - x0|, the Phi_M target
    category: str
    scene_id: int
    is_triplet: bool


def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Blur a (C,H,W) or (B,C,H,W) tensor.  Used for defocus and for drop blur."""
    single = x.dim() == 3
    if single:
        x = x.unsqueeze(0)
    k = max(3, int(2 * round(3 * sigma) + 1))
    half = (k - 1) / 2.0
    c = torch.arange(k, dtype=x.dtype, device=x.device) - half
    g = torch.exp(-(c ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    ch = x.shape[1]
    pad = k // 2
    x = F.pad(x, (pad, pad, 0, 0), mode="reflect")
    x = F.conv2d(x, g.view(1, 1, 1, k).expand(ch, 1, 1, k), groups=ch)
    x = F.pad(x, (0, 0, pad, pad), mode="reflect")
    x = F.conv2d(x, g.view(1, 1, k, 1).expand(ch, 1, k, 1), groups=ch)
    return x.squeeze(0) if single else x


def _background(h: int, w: int, night: bool, gen: torch.Generator) -> torch.Tensor:
    """Structured scene: smooth gradient + hard edges + texture.  Hard edges
    matter -- a pure-noise background would make edge/structure losses
    meaningless."""
    yy = torch.linspace(0, 1, h).view(h, 1).expand(h, w)
    xx = torch.linspace(0, 1, w).view(1, w).expand(h, w)
    base = 0.35 * yy + 0.25 * xx
    img = torch.stack([base, base * 0.9 + 0.05, base * 0.8 + 0.1], 0)

    # rectangular structures -> hard edges
    for _ in range(6):
        y0 = int(torch.randint(0, max(1, h - 8), (1,), generator=gen).item())
        x0 = int(torch.randint(0, max(1, w - 8), (1,), generator=gen).item())
        bh = int(torch.randint(4, max(5, h // 3), (1,), generator=gen).item())
        bw = int(torch.randint(4, max(5, w // 3), (1,), generator=gen).item())
        col = torch.rand(3, 1, 1, generator=gen)
        img[:, y0:y0 + bh, x0:x0 + bw] = col

    img = img + 0.03 * torch.randn(3, h, w, generator=gen)      # texture

    if night:
        img = img * 0.22                                        # global darkening
        # artificial light sources: the failure case the spec cares about
        n_lights = int(torch.randint(1, 4, (1,), generator=gen).item())
        gy = torch.arange(h).view(h, 1).float()
        gx = torch.arange(w).view(1, w).float()
        for _ in range(n_lights):
            cy = torch.randint(0, h, (1,), generator=gen).float()
            cx = torch.randint(0, w, (1,), generator=gen).float()
            r = float(torch.randint(max(2, h // 12), max(3, h // 5), (1,), generator=gen))
            glow = torch.exp(-((gy - cy) ** 2 + (gx - cx) ** 2) / (2 * r ** 2))
            img = img + glow.unsqueeze(0) * 0.9
    return img.clamp(0, 1)


def _drop_field(h: int, w: int, n: int, gen: torch.Generator):
    """Elliptical raindrops -> (mask (1,H,W) in [0,1], refracted content D)."""
    gy = torch.arange(h).view(h, 1).float()
    gx = torch.arange(w).view(1, w).float()
    m = torch.zeros(1, h, w)
    for _ in range(n):
        cy = torch.randint(0, h, (1,), generator=gen).float()
        cx = torch.randint(0, w, (1,), generator=gen).float()
        ry = float(torch.randint(2, max(3, h // 10), (1,), generator=gen))
        rx = ry * float(0.6 + 0.8 * torch.rand(1, generator=gen))
        d = ((gy - cy) / ry) ** 2 + ((gx - cx) / rx) ** 2
        m = torch.maximum(m, torch.exp(-(d ** 2) * 2.0).unsqueeze(0))
    return m.clamp(0, 1)


def make_sample(h: int = 64, w: int = 64, category: str = "day_bg_focus",
                scene_id: int = 0, seed: int = 0,
                background: torch.Tensor | None = None) -> Sample:
    """One fixture.  Pass `background` to share a scene across frames."""
    assert category in CATEGORIES, category
    gen = torch.Generator().manual_seed(seed)
    night = category.startswith("night")
    rd_focus = category.endswith("rd_focus")

    b0 = _background(h, w, night, gen) if background is None else background.clone()

    # ---- x0: raindrop-free, but defocused iff the camera focused on the drops
    x0 = _gaussian_blur(b0, sigma=2.0) if rd_focus else b0.clone()

    # ---- raindrops
    n_drops = int(torch.randint(4, 12, (1,), generator=gen).item())
    m = _drop_field(h, w, n_drops, gen)
    # refracted content: an inverted, blurred, displaced view of the scene
    ref = _gaussian_blur(torch.flip(x0, dims=[2]), sigma=1.0 if rd_focus else 3.0)
    ref = (ref * 0.7 + 0.15).clamp(0, 1)
    if not rd_focus:
        m = _gaussian_blur(m, sigma=1.5).clamp(0, 1)   # bg-focused -> blurry drops

    # spec §1.3 degradation model
    x_tilde = ((1 - m) * x0 + m * ref).clamp(0, 1)
    x_tilde = (x_tilde + 0.004 * torch.randn(3, h, w, generator=gen)).clamp(0, 1)

    # ---- Phi_M target, exactly as spec §1.3 specifies.  MASK_FLOOR is imported
    # from the dataset module, never re-typed: a fixture normalised on a
    # different floor from the real loader would make every fixture-based test
    # validate a target the training pipeline does not produce.
    raw = (x_tilde - x0).abs().sum(0, keepdim=True)
    S = max(float(raw.max()), MASK_FLOOR)
    mask = (raw / S).clamp(0, 1)

    return Sample(x_tilde, x0, b0, mask, category, scene_id, rd_focus)


def make_scene(n_frames: int = 5, h: int = 64, w: int = 64,
               category: str = "day_bg_focus", scene_id: int = 0,
               seed: int = 0) -> List[Sample]:
    """A stationary-camera scene: identical background, drops move per frame.
    This is the structure Stage-3 median fusion exploits (V11)."""
    gen = torch.Generator().manual_seed(seed)
    bg = _background(h, w, category.startswith("night"), gen)
    return [make_sample(h, w, category, scene_id, seed * 1000 + i, background=bg)
            for i in range(n_frames)]


def make_batch(bs: int = 2, h: int = 64, w: int = 64, seed: int = 0,
               categories: List[str] | None = None):
    """Batched dict for tests.  Covers all four categories by default so V4
    exercises both focus branches of the adaptive gate."""
    cats = categories or [CATEGORIES[i % len(CATEGORIES)] for i in range(bs)]
    ss = [make_sample(h, w, cats[i], scene_id=i, seed=seed + i) for i in range(bs)]
    return {
        "x_tilde": torch.stack([s.x_tilde for s in ss]),
        "x0":      torch.stack([s.x0 for s in ss]),
        "b0":      torch.stack([s.b0 for s in ss]),
        "mask":    torch.stack([s.mask for s in ss]),
        "category": [s.category for s in ss],
        "is_triplet": torch.tensor([s.is_triplet for s in ss]),
    }


def make_drop_free_crop(h: int = 64, w: int = 64, seed: int = 0):
    """A crop with NO raindrops, only sensor noise.  Used by V5: this is the
    input that makes a naive `raw / (max + 1e-6)` normaliser amplify pure noise
    to full [0,1] range and train Phi_M to hallucinate drops."""
    gen = torch.Generator().manual_seed(seed)
    b0 = _background(h, w, False, gen)
    x_tilde = (b0 + 0.004 * torch.randn(3, h, w, generator=gen)).clamp(0, 1)
    return x_tilde, b0
