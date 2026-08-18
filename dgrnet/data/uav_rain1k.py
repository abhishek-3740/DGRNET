"""
UAV-Rain1k dataset loader for DGRNet pre-training.

Directory layout::

    <root>/train/input/<id>.png     x~   rainy UAV image
    <root>/train/target/<id>.png    b0   clean ground truth
    <root>/test/input/<id>.png      (held out for final evaluation)
    <root>/test/target/<id>.png

UAV-Rain1k is a PAIRED dataset: there is no intermediate defocused state x0.
For every sample, x0 == b0, which means:

  * ``is_triplet`` is always False.
  * The mask target ``|x~ - x0|`` == ``|x~ - b0|`` == ``|input - target|``.
    This is correct because UAV rain streaks are a purely *additive / occlusive*
    degradation with NO focus shift -- the camera is always focused on the scene,
    and rain streaks are out-of-focus blurs in the foreground.  There is no
    "drops removed, background still defocused" intermediate state.
  * The auxiliary head is supervised on b0 (since x0 == b0), which degenerates
    to pure deep supervision -- still useful, but no longer the operator
    decomposition the Raindrop Clarity triplets provide.  ``w_aux`` should be
    lowered accordingly in the config (0.05 vs 0.30).

Validation split:
    A deterministic 10% holdout from the train/ folder, selected by hashing
    the image basename.  The test/ folder is reserved for final evaluation
    and is NEVER used during training or validation.  This prevents leaking
    test information into the training loop.

This module is designed to be a drop-in replacement for RaindropClarity in
the training pipeline.  It returns the same dict keys so the loss, engine,
and validation code work unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Optional

import random
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .raindrop_clarity import MASK_FLOOR, _load, normalise_mask, raw_mask
from .transforms import paired_geometric, paired_random_crop

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")


def _in_val_split(basename: str, val_frac: float = 0.10, seed: int = 42) -> bool:
    """Deterministic hash-based split.  Returns True if the image belongs to
    the validation set.

    Uses SHA-256 of ``seed:basename`` mapped to [0, 1) so the split is:
      * reproducible across runs and machines,
      * stable when images are added or removed (unlike index-based methods),
      * uniform with no scene leakage (UAV-Rain1k has no scene structure).
    """
    h = hashlib.sha256(f"{seed}:{basename}".encode()).hexdigest()
    # Take the first 8 hex digits -> 32-bit integer -> [0, 1)
    return (int(h[:8], 16) / 0xFFFFFFFF) < val_frac


class UAVRain1k(Dataset):
    """UAV-Rain1k paired rain removal dataset.

    Returns dict(x_tilde, x0, b0, mask, category, scene_id, is_triplet) --
    the same interface as RaindropClarity so the training engine, loss, and
    validation code work unchanged.

    Parameters
    ----------
    root : str
        Path to the UAV-Rain1k root containing ``train/`` and ``test/`` dirs.
    patch_size : int
        Crop size for training.  Ignored when ``train=False``.
    train : bool
        If True, applies random crop + geometric augmentation.
    split : str
        ``"train"`` / ``"val"`` / ``"all"`` / ``"test"``.
        * ``"train"`` / ``"val"``: 90/10 hash-based split of ``train/``.
        * ``"all"``: all images from ``train/`` (no split).
        * ``"test"``: images from ``test/`` (final evaluation only).
    val_frac : float
        Fraction for the validation holdout (default 0.10).
    cache_path : str or None
        JSON file for per-image mask scale S cache.
    seed : int
        Seed for the hash-based split.
    limit : int or None
        Subsample for smoke tests (stride, not truncate).
    """

    def __init__(self, root: str, patch_size: int = 128, train: bool = True,
                 split: str = "all", val_frac: float = 0.10,
                 cache_path: Optional[str] = None, seed: int = 42,
                 limit: Optional[int] = None,
                 mask_floor: Optional[float] = None):
        assert split in ("all", "train", "val", "test"), split
        self.patch = patch_size
        self.train = train
        self.seed = seed
        self.samples: List[Dict] = []
        # EVERY attribute is set before the early returns below.  Returning from
        # __init__ with cache_path/scale_cache undefined leaves a half-built
        # object whose failure surfaces later as an AttributeError far from the
        # real cause (a wrong data_root).
        self.cache_path = cache_path
        self.scale_cache: Dict[str, float] = {}
        # None -> the module default.  UAV-Rain1k has genuinely rain-free
        # regions, unlike Raindrop Clarity, so here the floor actually engages
        # and must be re-derived: tools/measure_mask_floor.py --config <uav cfg>
        self.mask_floor = mask_floor

        # Choose which subfolder to scan
        if split == "test":
            subfolder = "test"
        else:
            subfolder = "train"

        input_dir = os.path.join(root, subfolder, "input")
        target_dir = os.path.join(root, subfolder, "target")

        if not os.path.isdir(input_dir):
            print(f"[UAVRain1k] missing {input_dir} -- skipped")
            return
        if not os.path.isdir(target_dir):
            print(f"[UAVRain1k] missing {target_dir} -- skipped")
            return

        # Pair by basename
        input_files = sorted(
            f for f in os.listdir(input_dir)
            if f.lower().endswith(IMG_EXT)
        )

        for f in input_files:
            target_path = os.path.join(target_dir, f)
            if not os.path.exists(target_path):
                continue

            # Deterministic 90/10 train/val split from train/ folder
            if split in ("train", "val"):
                is_val = _in_val_split(f, val_frac, seed)
                if split == "train" and is_val:
                    continue
                if split == "val" and not is_val:
                    continue

            basename = os.path.splitext(f)[0]
            self.samples.append(dict(
                x_tilde=os.path.join(input_dir, f),
                x0=target_path,          # x0 == b0 for paired data
                b0=target_path,
                scene_id=f"uav/{basename}",   # unique per image -> Stage 3
                                              # degrades to per-frame prediction
                category="uav_rain",
                is_triplet=False,
            ))

        # Subsample for smoke tests (stride, not truncate)
        if limit is not None and len(self.samples) > limit:
            stride = max(1, len(self.samples) // limit)
            self.samples = self.samples[::stride][:limit]
            print(f"[UAVRain1k] limited to {len(self.samples)} samples "
                  f"(stride {stride})")

        if cache_path and os.path.exists(cache_path):
            with open(cache_path) as fh:
                self.scale_cache = json.load(fh)

        print(f"[UAVRain1k] split={split}: {len(self.samples)} samples")
        self.precompute_scales()

    def __len__(self) -> int:
        return len(self.samples)

    def scene_index(self) -> Dict[str, List[int]]:
        """scene_id -> [sample indices].  Each UAV-Rain1k image is its own
        'scene', so Stage-3 gracefully degrades to per-frame prediction."""
        out: Dict[str, List[int]] = {}
        for i, s in enumerate(self.samples):
            out.setdefault(s["scene_id"], []).append(i)
        return out

    def precompute_scales(self):
        """Compute S over the FULL image for every sample, at index time.

        Same logic as RaindropClarity.precompute_scales: the normaliser is
        cached per image so every crop drawn from one frame shares a consistent
        mask scale.
        """
        missing = [s for s in self.samples if s["x_tilde"] not in self.scale_cache]
        if not missing:
            return
        print(f"[UAVRain1k] computing mask scales for {len(missing)} images "
              f"({len(self.scale_cache)} cached)")
        for n, s in enumerate(missing, 1):
            raw = raw_mask(_load(s["x_tilde"]), _load(s["x0"]))
            self.scale_cache[s["x_tilde"]] = float(raw.max())
            if n % 200 == 0:
                print(f"    {n}/{len(missing)}")
        self.save_cache()

    def save_cache(self):
        if self.cache_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)),
                        exist_ok=True)
            with open(self.cache_path, "w") as fh:
                json.dump(self.scale_cache, fh)
            print(f"[UAVRain1k] mask scales -> {self.cache_path}")

    def _rng(self, i: int) -> random.Random:
        """A fresh generator per __getitem__ call.  Same logic as
        RaindropClarity._rng: torch.initial_seed() is set per worker AND
        re-derived every epoch, giving different crops across workers and epochs
        while staying reproducible."""
        return random.Random((torch.initial_seed() + i) % (2 ** 32))

    def __getitem__(self, i: int) -> Dict:
        s = self.samples[i]
        x_tilde = _load(s["x_tilde"])
        # x0 IS b0 on paired data -- decode the file once and share the tensor
        # rather than reading and JPEG/PNG-decoding the same image twice per
        # sample, every epoch.  They are never mutated in place: the transforms
        # build a new dict, and crops/flips return views or copies.
        target = _load(s["b0"])
        x0 = b0 = target

        raw_full = raw_mask(x_tilde, x0)
        S = self.scale_cache.get(s["x_tilde"], float(raw_full.max()))
        item = dict(x_tilde=x_tilde, x0=x0, b0=b0,
                    mask=normalise_mask(raw_full, S, self.mask_floor),
                    category=s["category"], scene_id=s["scene_id"],
                    is_triplet=s["is_triplet"])

        if self.train:
            rng = self._rng(i)
            item = paired_random_crop(item, self.patch, rng)
            item = paired_geometric(item, rng)
        return item
