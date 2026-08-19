"""Look at what Phi_M is actually being asked to predict.

Run this when Stage 0's mask loss does not descend.  A flat mask loss means the
target is not learnable, and there are only a few reasons for that -- this tool
distinguishes them instead of guessing.

    python -m dgrnet.tools.inspect_mask --config dgrnet/configs/dgrnet_uav_rain1k.yaml
    python -m dgrnet.tools.inspect_mask --config <cfg> --save-dir mask_preview -n 8

THE KEY NUMBER IS `concentration`: the share of the total |input - target|
difference that lives in the brightest 1 % of pixels.

    high (> ~0.30)  the difference is CONCENTRATED -- localised rain/drops.
                    This is a learnable target.
    low  (< ~0.10)  the difference is SPREAD OVER THE WHOLE FRAME.  That is not
                    rain; it is a global difference between the two images --
                    misaligned pairs, a brightness/gamma/compression shift, or
                    the wrong file paired with the wrong file.  Phi_M cannot
                    learn a mask from it, and Stage 0's loss will sit flat.

`--save-dir` writes side-by-side PNGs (input | target | difference | mask). Two
minutes looking at those answers the question faster than any statistic.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import yaml


def build(cfg, split, limit):
    if cfg.get("dataset_type", "raindrop_clarity") == "uav_rain1k":
        from ..data.uav_rain1k import UAVRain1k
        return UAVRain1k(root=cfg["data_root"], train=False, split=split,
                         cache_path=cfg.get("mask_scale_cache"),
                         seed=cfg.get("seed", 42),
                         val_frac=cfg.get("val_frac", 0.10),
                         mask_floor=cfg.get("mask_floor"), limit=limit)
    from ..data.raindrop_clarity import RaindropClarity
    return RaindropClarity(roots=cfg.get("val_roots") or cfg["roots"], train=False,
                           split="all" if split == "all" else split,
                           cache_path=cfg.get("mask_scale_cache"),
                           seed=cfg.get("seed", 42),
                           val_frac=cfg.get("val_frac", 0.05),
                           mask_floor=cfg.get("mask_floor"), limit=limit)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="all")
    ap.add_argument("-n", type=int, default=12, help="images to inspect")
    ap.add_argument("--save-dir", default=None, help="write side-by-side previews")
    a = ap.parse_args()

    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)
    ds = build(cfg, a.split, None)
    if len(ds) == 0:
        print("ERROR: dataset is empty -- check the data path in the config.")
        return 1
    n = min(a.n, len(ds))
    print(f"  inspecting {n} of {len(ds)} frames from split '{a.split}'")
    print(f"  mask_floor in use: {cfg.get('mask_floor', '(default 0.25)')}\n")

    rows, conc_all, frac_all = [], [], []
    for i in range(n):
        it = ds[i]
        x, t, m = it["x_tilde"], it["b0"], it["mask"]
        raw = (x - t).abs().sum(0)                       # (H,W), range [0,3]
        flat = raw.flatten()
        k = max(1, int(0.01 * flat.numel()))
        top = torch.topk(flat, k).values.sum()
        conc = float(top / flat.sum().clamp_min(1e-8))   # share in brightest 1%
        frac = float((m >= 0.5).float().mean())
        rows.append((i, float(raw.max()), float(raw.mean()), float(m.mean()),
                     frac, conc, tuple(x.shape[-2:])))
        conc_all.append(conc); frac_all.append(frac)

    print(f"  {'#':>3} {'raw.max':>8} {'raw.mean':>9} {'mask.mean':>10} "
          f"{'%>=0.5':>8} {'concentr':>9}  size")
    for i, rmax, rmean, mmean, frac, conc, size in rows:
        print(f"  {i:>3} {rmax:>8.3f} {rmean:>9.4f} {mmean:>10.4f} "
              f"{100*frac:>7.3f}% {conc:>9.3f}  {size[1]}x{size[0]}")

    conc_m, frac_m = float(np.mean(conc_all)), float(np.mean(frac_all))
    print(f"\n  mean concentration (top 1% share): {conc_m:.3f}")
    print(f"  mean fraction of pixels >= 0.5   : {100*frac_m:.3f}%")

    print("\n  VERDICT:")
    if conc_m < 0.10:
        print("  !! NOT LEARNABLE. The difference is spread across the whole frame,")
        print("     not localised in rain. Phi_M cannot learn a mask from this and")
        print("     Stage 0's loss will stay flat -- which is exactly what a flat")
        print("     mask loss means. Likely causes, in order:")
        print("       1. input/ and target/ are MISPAIRED (file N in one folder is")
        print("          not the clean version of file N in the other)")
        print("       2. a global brightness / gamma / compression difference")
        print("       3. the pairs are spatially misaligned (shifted or resized)")
        print("     Open the --save-dir previews: if the 'difference' panel looks")
        print("     like the whole scene rather than streaks, it is 1 or 3.")
    elif frac_m < 0.0005:
        print("  !! TARGET NEARLY EMPTY. Under 0.05% of pixels reach 0.5, so there is")
        print("     almost no positive class. Check mask_floor -- if it is far above")
        print("     the real difference amplitude it crushes the target to zero.")
        print("     Run: python -m dgrnet.tools.measure_mask_floor --config <cfg>")
    elif frac_m > 0.35:
        print("  !! TARGET NEARLY SATURATED. Over 35% of pixels are 'rain', so the")
        print("     mask carries little information. Check that target/ is the CLEAN")
        print("     image and the two folders are not swapped.")
    else:
        print("  -> LOOKS LEARNABLE. The difference is localised and the positive")
        print("     class is a sane fraction. If Stage 0's loss is still flat, the")
        print("     problem is optimisation (lr/steps), not the target.")

    if a.save_dir:
        from PIL import Image
        os.makedirs(a.save_dir, exist_ok=True)
        for i in range(min(n, 8)):
            it = ds[i]
            x, t, m = it["x_tilde"], it["b0"], it["mask"]
            raw = (x - t).abs().sum(0)
            raw = (raw / raw.max().clamp_min(1e-8)).unsqueeze(0).repeat(3, 1, 1)
            panels = [x, t, raw, m.repeat(3, 1, 1)]
            grid = torch.cat([p.clamp(0, 1) for p in panels], dim=2)
            arr = (grid.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            Image.fromarray(arr).save(os.path.join(a.save_dir, f"mask_{i:03d}.png"))
        print(f"\n  wrote previews to {a.save_dir}/  (input | target | difference | mask)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
