"""V5 -- mask normaliser floor + transform safety.  Plan A3."""
import sys, os, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from dgrnet.data.raindrop_clarity import raw_mask, normalise_mask, MASK_FLOOR, FixtureDataset
from dgrnet.data.fixtures import make_drop_free_crop, make_sample
from dgrnet.data.transforms import (paired_random_crop, paired_geometric,
                                    pad_to_multiple, unpad)

fails = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


print("\n=== V5: mask normalisation ===")

# --- the failure this test exists for -----------------------------------
x_tilde, b0 = make_drop_free_crop(64, 64, seed=7)
raw = raw_mask(x_tilde, b0)
S_naive = float(raw.max())
m_good = normalise_mask(raw)
m_naive = (raw / (S_naive + 1e-6)).clamp(0, 1)      # what the spec forbids

print(f"  drop-free crop: raw.max() = {S_naive:.5f}  (floor = {MASK_FLOOR})")
check("floor engages on a drop-free crop", S_naive < MASK_FLOOR,
      f"{S_naive:.5f} < {MASK_FLOOR}")
check("floored mask stays near zero", float(m_good.max()) < 0.6,
      f"max = {float(m_good.max()):.4f}")
check("floored mask mean is tiny", float(m_good.mean()) < 0.05,
      f"mean = {float(m_good.mean()):.5f}")
check("naive '/(max+1e-6)' saturates to full range (the bug we avoid)",
      float(m_naive.max()) > 0.99,
      f"naive max = {float(m_naive.max()):.4f}, mean = {float(m_naive.mean()):.4f} "
      f"vs floored mean {float(m_good.mean()):.5f}")
check("no NaN/Inf from the floored normaliser", torch.isfinite(m_good).all().item())

# --- exactly-zero input: the crash path ---------------------------------
z = torch.zeros(1, 32, 32)
mz = normalise_mask(z)
check("all-zero raw -> no NaN", torch.isfinite(mz).all().item() and float(mz.max()) == 0.0)

# --- a crop WITH drops must still normalise to full range ---------------
s = make_sample(64, 64, "day_bg_focus", seed=3)
rw = raw_mask(s.x_tilde, s.x0)
md = normalise_mask(rw)
check("crop with drops reaches high mask values", float(md.max()) > 0.9,
      f"max = {float(md.max()):.3f}, raw.max = {float(rw.max()):.3f}")
check("mask histogram is bimodal (bg mass near 0)",
      float((md < 0.1).float().mean()) > 0.5,
      f"{100 * float((md < 0.1).float().mean()):.1f}% of pixels < 0.1")

# --- cached full-image scale keeps crops consistent ---------------------
print("\n--- full-image scale vs per-crop scale ---")
full_raw = raw_mask(s.x_tilde, s.x0)
S_full = float(full_raw.max())
sub = full_raw[..., :16, :16]                       # a corner crop
per_crop = float(sub.max())
a = normalise_mask(sub, S_full)                     # correct: shared scale
b = normalise_mask(sub)                             # wrong: per-crop scale
check("per-crop scale differs from full-image scale (why caching matters)",
      abs(per_crop - S_full) > 1e-4, f"crop {per_crop:.3f} vs full {S_full:.3f}")
check("shared-scale mask <= per-crop-scale mask", float(a.max()) <= float(b.max()) + 1e-6,
      f"{float(a.max()):.3f} <= {float(b.max()):.3f}")

# --- transforms: geometric only -----------------------------------------
print("\n--- transforms (geometric only, spec §6) ---")
item = dict(x_tilde=s.x_tilde, x0=s.x0, b0=s.b0, mask=s.mask,
            category=s.category, is_triplet=s.is_triplet)
rng = random.Random(0)
g = paired_geometric({k: (v.clone() if torch.is_tensor(v) else v) for k, v in item.items()}, rng)
check("geometric preserves the pixel value multiset (no photometric change)",
      torch.allclose(torch.sort(g["x_tilde"].flatten())[0],
                     torch.sort(item["x_tilde"].flatten())[0]))
check("geometric applies the SAME transform to every spatial tensor",
      torch.allclose(g["x_tilde"], torch.flip(item["x_tilde"], [-1]))
      == torch.allclose(g["mask"], torch.flip(item["mask"], [-1])))
check("metadata survives transforms", g["category"] == s.category)

c = paired_random_crop({k: (v.clone() if torch.is_tensor(v) else v)
                        for k, v in item.items()}, 32, random.Random(1))
check("crop size correct", c["x_tilde"].shape[-2:] == (32, 32) and c["mask"].shape[-2:] == (32, 32))
small = paired_random_crop({k: (v[..., :16, :16].clone() if torch.is_tensor(v) else v)
                            for k, v in item.items()}, 32, random.Random(1))
check("crop pads when image < patch", small["x_tilde"].shape[-2:] == (32, 32))

# --- padding to multiple of 32 ------------------------------------------
print("\n--- pad_to_multiple(32) (spec §1.2) ---")
for (h, w) in [(64, 64), (129, 193), (720, 480), (33, 31)]:
    p, hw = pad_to_multiple(torch.rand(1, 3, h, w), 32)
    ph, pw = p.shape[-2:]
    ok = ph % 32 == 0 and pw % 32 == 0 and unpad(p, hw).shape[-2:] == (h, w)
    check(f"{h}x{w} -> {ph}x{pw}, round-trips", ok)

# --- FixtureDataset --------------------------------------------------------
print("\n--- FixtureDataset ---")
ds = FixtureDataset(n=16, size=64, frames_per_scene=4)
check("dataset length", len(ds) == 16, f"= {len(ds)}")
check("scene_index groups frames", all(len(v) == 4 for v in ds.scene_index().values()),
      f"scenes = {list(ds.scene_index().keys())}")
it = ds[0]
check("item has all keys", set(["x_tilde", "x0", "b0", "mask", "category",
                                "scene_id", "is_triplet"]).issubset(it.keys()))

# --- per-call RNG: the DataLoader-worker fix -----------------------------
print("\n--- crop RNG is derived per call, not stored on the dataset ---")
from dgrnet.data.raindrop_clarity import RaindropClarity

ds_empty = RaindropClarity(roots=[], patch_size=64, train=True)
check("dataset no longer carries a shared self.rng", not hasattr(ds_empty, "rng"))

# torch.initial_seed() is what the DataLoader varies per worker AND per epoch.
torch.manual_seed(1000)
a1 = [ds_empty._rng(0).random() for _ in range(3)]
torch.manual_seed(2000)
a2 = [ds_empty._rng(0).random() for _ in range(3)]
torch.manual_seed(1000)
a3 = [ds_empty._rng(0).random() for _ in range(3)]
check("a different worker/epoch seed gives different crops", a1 != a2,
      f"{a1[0]:.4f} vs {a2[0]:.4f}")
check("the same seed still reproduces exactly", a1 == a3)
check("different indices in one worker differ",
      ds_empty._rng(0).random() != ds_empty._rng(1).random())

print(f"\n=== V5 {'PASSED' if not fails else 'FAILED: ' + str(fails)} ===")
sys.exit(1 if fails else 0)
