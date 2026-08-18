"""
Raindrop Clarity dataset.  Plan step A3.

Directory layout (matches the NTIRE release and the existing
stage1_restormer/dataset_stage1_patch.py loader)::

    <root>/Drop/<scene>/<frame>.png     x~   raindrop-degraded input
    <root>/Blur/<scene>/<frame>.png     x0   drops removed, background defocused
    <root>/Clear/<scene>/<frame>.png    b0   clean sharp background

`Blur` exists only for raindrop-focused TRIPLETS.  For background-focused PAIRS
x0 == b0, so `Blur` is absent and `Clear` is used for both -- which is also why
the mask target is available for *all* samples, not just the triplets
(spec §1.3): for pairs, x~ - b0 == x~ - x0.

The dataset is not present on this machine (plan §0.1); every Phase-A test runs
against dgrnet/data/fixtures.py.  `normalise_mask` is deliberately a free
function so V5 can test it with no data on disk.
"""
from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import paired_geometric, paired_random_crop

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")

# THE single definition of the mask floor.  dgrnet/data/fixtures.py imports it
# from here rather than repeating the literal, so the fixture targets and the
# real targets can never be normalised on two different scales again.
# Derived from measurement, not assumed.  Over 40 fixture crops of each kind:
#     drop-free crops   max|x~-x0|_1  =  0.0254 .. 0.0318   (mean 0.028)
#     crops with drops  max|x~-x0|_1  =  0.4983 .. 2.2972   (mean 1.056)
# -> a clean ~16x empty gap.  The spec's original 0.05 sits INSIDE the noise
# band and maps worst-case noise to 0.64, which is exactly the hallucination
# target it was meant to prevent.  0.25 maps worst-case noise to 0.127 while
# leaving every real drop untouched (the faintest is 0.498, still >> 0.25).
#
# RE-MEASURE ON REAL DATA AT B2.  Fixture sensor noise (0.004/channel) is a
# guess at the real thing; run tools/measure_mask_floor.py against the real
# training set before trusting Stage-0's IoU >= 0.55 gate.
MASK_FLOOR = 0.25


# --------------------------------------------------------------------------
# the mask target
# --------------------------------------------------------------------------
def raw_mask(x_tilde: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
    """|x~ - x0| summed over channels -> (1,H,W), range [0,3]."""
    return (x_tilde - x0).abs().sum(-3, keepdim=True)


def normalise_mask(raw: torch.Tensor, scale: Optional[float] = None,
                   floor: Optional[float] = None) -> torch.Tensor:
    """m~ = clamp(raw / max(S, floor), 0, 1).  `floor` defaults to MASK_FLOOR.

    Spec §1.3.  The floor and the full-image scope are both load-bearing; do NOT
    simplify to ``raw / (raw.max() + 1e-6)``:

    * **Crash path** -- a crop landing on a drop-free region gives max(raw) ~ 0,
      dividing by it yields NaN and kills the run.
    * **Silent-poisoning path, which is worse** -- real sensors mean x~ - x0 is
      never exactly zero on a clean crop; it is noise around 0.004 (measured on
      fixtures: 0.028).  An epsilon of 1e-6 does nothing to that, so the
      normaliser amplifies pure sensor noise to full [0,1] range (a 36x gain on
      the measured crop) and trains Phi_M to hallucinate raindrops in clean
      regions.  The loss curve looks completely healthy while it happens.

    The floor makes drop-free crops divide by MASK_FLOOR and produce a near-zero
    mask -- the correct target.  The shipped value is 0.25, NOT the spec's
    original 0.05: measured, drop-free crops reach 0.0254-0.0318 and the faintest
    genuine drop is 0.498, so 0.05 sits inside the noise band and maps worst-case
    noise to 0.64 -- the exact hallucination it was introduced to prevent.  0.25
    maps it to 0.127 and leaves every real drop untouched.  Re-derive on real
    data with tools/measure_mask_floor.py before Stage 0 (B2).
    """
    # `floor` is a PARAMETER, not just the module constant, because the correct
    # value is dataset-dependent and must be re-derived per dataset
    # (tools/measure_mask_floor.py).  0.25 was measured on Raindrop Clarity,
    # where every crop contains drops so the floor never engages.  UAV-Rain1k is
    # aerial imagery with genuinely rain-free regions, so there the floor DOES
    # engage and a wrong value trains Phi_M to hallucinate rain from sensor
    # noise -- with no signature in the loss curve.  Making it configurable is
    # what lets a measured value actually be used instead of edited into source.
    f = MASK_FLOOR if floor is None else float(floor)
    assert f > 0, f"mask floor must be positive, got {f}"
    S = float(raw.max()) if scale is None else float(scale)
    return (raw / max(S, f)).clamp(0.0, 1.0)


# --------------------------------------------------------------------------
def _load(path: str) -> torch.Tensor:
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(img).permute(2, 0, 1).contiguous()


def _listdir(p: str) -> List[str]:
    return sorted(os.listdir(p)) if os.path.isdir(p) else []


class RaindropClarity(Dataset):
    """Returns dict(x_tilde, x0, b0, mask, category, scene_id, is_triplet).

    `scale_cache` stores the per-image mask normaliser S computed over the FULL
    image, so every crop drawn from one frame shares a consistent mask scale.
    Computing S per-crop would make the same raindrop produce different targets
    depending on what else the crop happened to contain.
    """

    def __init__(self, roots: List[Dict], patch_size: int = 128, train: bool = True,
                 cache_path: Optional[str] = None, seed: int = 42,
                 limit: Optional[int] = None, split: str = "all",
                 val_frac: float = 0.05, mask_floor: Optional[float] = None):
        assert split in ("all", "train", "val"), split
        # None -> the module default. Set it from the config once
        # tools/measure_mask_floor.py has been run on THIS dataset.
        self.mask_floor = mask_floor
        self.patch, self.train, self.seed = patch_size, train, seed
        # NO self.rng here.  A seeded Random stored on the dataset is COPIED into
        # every DataLoader worker, so all workers draw the identical crop and
        # flip sequence and that same sequence repeats every epoch.  __getitem__
        # seeds per call from torch's per-worker seed instead.
        self.samples: List[Dict] = []

        for r in roots:
            root, domain = r["path"], r["name"]           # 'day' | 'night'
            drop_dir = os.path.join(root, r.get("drop_dir", "Drop"))
            blur_dir = os.path.join(root, r.get("blur_dir", "Blur"))
            clear_dir = os.path.join(root, r.get("clear_dir", "Clear"))
            if not os.path.isdir(drop_dir):
                print(f"[RaindropClarity] missing {drop_dir} -- skipped")
                continue
            for scene in _listdir(drop_dir):
                if not os.path.isdir(os.path.join(drop_dir, scene)):
                    continue
                for f in _listdir(os.path.join(drop_dir, scene)):
                    if not f.lower().endswith(IMG_EXT):
                        continue
                    blur = os.path.join(blur_dir, scene, f)
                    clear = os.path.join(clear_dir, scene, f)
                    if not os.path.exists(clear):
                        continue
                    is_trip = os.path.exists(blur)
                    self.samples.append(dict(
                        x_tilde=os.path.join(drop_dir, scene, f),
                        x0=blur if is_trip else clear,      # pairs: x0 == b0
                        b0=clear,
                        scene_id=f"{domain}/{scene}",
                        category=f"{domain}_{'rd' if is_trip else 'bg'}_focus",
                        is_triplet=is_trip,
                    ))

        # ---- held-out split, BY SCENE -----------------------------------
        # Splitting by frame would leak: consecutive frames of one scene are
        # near-duplicates, so a frame-level val set is mostly images whose
        # neighbours were trained on, and every gate reads high.  Splitting by
        # scene_id is the only honest option here.  Deterministic given `seed`,
        # so the train and val instances partition the same scene list without
        # having to communicate.  Runs BEFORE `limit`, or a small dry-run limit
        # would leave the val side empty.
        if split != "all":
            scenes = sorted(set(s["scene_id"] for s in self.samples))
            n_held = max(1, int(round(len(scenes) * val_frac))) if scenes else 0
            held = set(random.Random(seed).sample(scenes, n_held))
            self.samples = [s for s in self.samples
                            if (s["scene_id"] in held) == (split == "val")]
            print(f"[RaindropClarity] split={split}: {len(self.samples)} samples "
                  f"from {n_held}/{len(scenes)} held-out scenes (seed {seed})")

        # `limit` keeps a deterministic, scene-spread slice for CPU smoke tests
        # (it strides rather than truncating, so a limit of 12 does not land
        # entirely inside one scene).
        if limit is not None and len(self.samples) > limit:
            stride = max(1, len(self.samples) // limit)
            self.samples = self.samples[::stride][:limit]
            print(f"[RaindropClarity] limited to {len(self.samples)} samples "
                  f"(stride {stride})")

        self.cache_path = cache_path
        self.scale_cache: Dict[str, float] = {}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path) as fh:
                self.scale_cache = json.load(fh)
        print(f"[RaindropClarity] {len(self.samples)} samples, "
              f"{len(set(s['scene_id'] for s in self.samples))} scenes")
        self.precompute_scales()

    def __len__(self) -> int:
        return len(self.samples)

    def scene_index(self) -> Dict[str, List[int]]:
        """scene_id -> [sample indices].  Stage-3 groups by this, NOT by image
        similarity (plan §4.3).  Scenes of size 1 must fall through to the
        per-frame prediction rather than crash the median."""
        out: Dict[str, List[int]] = {}
        for i, s in enumerate(self.samples):
            out.setdefault(s["scene_id"], []).append(i)
        return out

    def precompute_scales(self):
        """Compute S over the FULL image for every sample, at index time.

        Spec §1.3 says the normaliser is "cached at dataset-index time, not
        per-crop".  The previous version filled the dict lazily inside
        __getitem__ from a `raw_full` it had just computed anyway -- so the cache
        saved no work at all, was never persisted (`save_cache` had no caller),
        and was discarded whole every time the curriculum rebuilt the dataset.

        Only images missing from the JSON are read, so this costs one full pass
        on the first run and nothing on every run after it.
        """
        missing = [s for s in self.samples if s["x_tilde"] not in self.scale_cache]
        if not missing:
            return
        print(f"[RaindropClarity] computing mask scales for {len(missing)} images "
              f"({len(self.scale_cache)} cached)")
        for n, s in enumerate(missing, 1):
            raw = raw_mask(_load(s["x_tilde"]), _load(s["x0"]))
            self.scale_cache[s["x_tilde"]] = float(raw.max())
            if n % 500 == 0:
                print(f"    {n}/{len(missing)}")
        self.save_cache()

    def save_cache(self):
        if self.cache_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)), exist_ok=True)
            with open(self.cache_path, "w") as fh:
                json.dump(self.scale_cache, fh)
            print(f"[RaindropClarity] mask scales -> {self.cache_path}")

    def _rng(self, i: int) -> random.Random:
        """A fresh generator per __getitem__ call.

        torch.initial_seed() is set per worker AND re-derived every epoch by the
        DataLoader, so this gives different crops in different workers and
        different crops on the next pass over the same index -- while staying
        reproducible for a fixed global seed.
        """
        return random.Random((torch.initial_seed() + i) % (2 ** 32))

    def __getitem__(self, i: int) -> Dict:
        s = self.samples[i]
        x_tilde, x0, b0 = _load(s["x_tilde"]), _load(s["x0"]), _load(s["b0"])

        raw_full = raw_mask(x_tilde, x0)
        # FULL-image scale, precomputed at index time (falls back for a sample
        # added after construction).
        S = self.scale_cache.get(s["x_tilde"], float(raw_full.max()))
        item = dict(x_tilde=x_tilde, x0=x0, b0=b0,
                    mask=normalise_mask(raw_full, S, self.mask_floor),
                    category=s["category"], scene_id=s["scene_id"],
                    is_triplet=s["is_triplet"])

        if self.train:
            rng = self._rng(i)
            item = paired_random_crop(item, self.patch, rng)
            item = paired_geometric(item, rng)            # geometric only
        return item


class FixtureDataset(Dataset):
    """Fixture-backed stand-in with the identical interface, so the training
    engine and Stage-3 code can be exercised with no data on disk."""

    def __init__(self, n: int = 16, size: int = 64, frames_per_scene: int = 4, seed: int = 0):
        from .fixtures import CATEGORIES, make_scene
        self.items, self._scenes = [], {}
        n_scenes = max(1, n // frames_per_scene)
        for sc in range(n_scenes):
            cat = CATEGORIES[sc % len(CATEGORIES)]
            for fr in make_scene(frames_per_scene, size, size, cat, sc, seed + sc):
                self._scenes.setdefault(f"s{sc}", []).append(len(self.items))
                self.items.append(dict(
                    x_tilde=fr.x_tilde, x0=fr.x0, b0=fr.b0, mask=fr.mask,
                    category=fr.category, scene_id=f"s{sc}", is_triplet=fr.is_triplet))

    def __len__(self):
        return len(self.items)

    def scene_index(self):
        return self._scenes

    def __getitem__(self, i):
        return self.items[i]
