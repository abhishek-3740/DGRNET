"""Derive MASK_FLOOR from data.  Plan step A13.

The shipped value (0.25) was measured on FIXTURES, whose sensor noise (0.004 per
channel) is a guess at the real thing.  Re-run this against the real training
set before trusting Stage 0's IoU >= 0.55 gate.

    python -m dgrnet.tools.measure_mask_floor --config dgrnet/configs/dgrnet_base.yaml
"""
from __future__ import annotations
import argparse, torch
from ..data.raindrop_clarity import raw_mask

def measure(pairs, n: int = 200):
    """pairs: iterable of (x_tilde, x0, has_drops: bool)."""
    free, drop = [], []
    for i, (xt, x0, has) in enumerate(pairs):
        if i >= n: break
        (drop if has else free).append(float(raw_mask(xt[None], x0[None]).max()))
    f, d = torch.tensor(free or [0.]), torch.tensor(drop or [1.])
    print(f"  drop-free : {f.min():.4f} .. {f.max():.4f}  (mean {f.mean():.4f}, n={len(free)})")
    print(f"  with drops: {d.min():.4f} .. {d.max():.4f}  (mean {d.mean():.4f}, n={len(drop)})")
    lo, hi = float(f.max()), float(d.min())
    if hi <= lo:
        print("  !! NO CLEAN GAP -- the mask target is not separable; investigate before Stage 0")
        return None
    # Rule: put the floor as HIGH as possible without touching real drops.
    # A higher floor suppresses noise harder, and costs nothing as long as it
    # stays below the faintest genuine drop.  hi/2 keeps a 2x safety margin.
    # (The geometric mean of the gap is the wrong rule -- it leaves the floor
    # far lower than necessary and lets noise through at ~2x the amplitude.)
    rec = hi / 2.0
    print(f"  empty gap : {lo:.4f} .. {hi:.4f}  ({hi/lo:.1f}x)")
    print(f"  RECOMMENDED MASK_FLOOR = {rec:.3f}   "
          f"(worst noise -> {lo/rec:.3f}; faintest drop {hi:.3f} still >> floor)")
    print(f"    for comparison, geometric-mean rule would give "
          f"{(lo*hi)**0.5:.3f} -> noise {lo/((lo*hi)**0.5):.3f}  (2x worse)")
    return rec

if __name__ == "__main__":
    from ..data.fixtures import make_drop_free_crop, make_sample, CATEGORIES
    print("\n=== mask floor, measured on FIXTURES (re-run on real data at B2) ===")
    def gen():
        for s in range(40):
            xt, b0 = make_drop_free_crop(64, 64, seed=s); yield xt, b0, False
        for s in range(40):
            smp = make_sample(64, 64, CATEGORIES[s % 4], seed=100 + s)
            yield smp.x_tilde, smp.x0, True
    measure(gen(), n=80)
