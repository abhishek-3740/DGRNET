"""Derive MASK_FLOOR from data.  Plan step A13.

The shipped value (0.25) was measured on FIXTURES, whose sensor noise (0.004 per
channel) is a guess at the real thing.  Re-run this against the real training
set before trusting Stage 0's IoU >= 0.55 gate.

    python -m dgrnet.tools.measure_mask_floor --config dgrnet/configs/dgrnet_base.yaml
"""
from __future__ import annotations
import argparse, torch
from ..data.raindrop_clarity import raw_mask, _load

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

def measure_real(root: str, n_images: int = 200, crop: int = 128,
                 crops_per_image: int = 8, seed: int = 0):
    """Measure the floor on REAL data, with no hand-labelling.

    The fixture path above knows which crops are drop-free because it made them.
    Real data has no such label, and inventing one by thresholding would be
    circular -- the threshold is exactly what we are trying to derive.

    So instead: draw many random crops, take each crop's `max |x~ - x0|`, and
    look at the distribution.  If the mask target is separable at all, that
    distribution is bimodal -- a tight noise cluster near zero and a broad drop
    cluster far above it -- and the floor belongs in the empty gap between them.
    The gap is found as the largest MULTIPLICATIVE jump between consecutive
    sorted values (multiplicative, not absolute: these span orders of magnitude,
    and an absolute rule just finds the biggest number).
    """
    import random

    from ..data.raindrop_clarity import MASK_FLOOR, RaindropClarity, _load

    ds = RaindropClarity(roots=[{"name": "d", "path": root}], patch_size=crop,
                         train=False)
    if len(ds) == 0:
        print(f"  !! no samples under {root} -- expected Drop/, Blur/, Clear/ inside")
        return None

    rng = random.Random(seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    idxs = idxs[:n_images]

    maxima = []
    for k, i in enumerate(idxs, 1):
        s = ds.samples[i]
        xt, x0 = _load(s["x_tilde"]), _load(s["x0"])
        raw = raw_mask(xt[None], x0[None])[0, 0]
        H, W = raw.shape
        if H < crop or W < crop:
            maxima.append(float(raw.max()))
            continue
        for _ in range(crops_per_image):
            y = rng.randint(0, H - crop)
            x = rng.randint(0, W - crop)
            maxima.append(float(raw[y:y + crop, x:x + crop].max()))
        if k % 50 == 0:
            print(f"    {k}/{len(idxs)} images")

    v = torch.tensor(sorted(maxima))
    n = v.numel()
    print(f"\n  {n:,} crops of {crop}px from {len(idxs)} images under {root}")
    print("  percentiles of per-crop max |x~ - x0|:")
    for p in (1, 5, 10, 25, 50, 75, 95, 99):
        print(f"    p{p:<3d} {float(v[min(n - 1, int(n * p / 100))]):.4f}")
    print(f"    min  {float(v[0]):.4f}      max  {float(v[-1]):.4f}")

    # largest multiplicative gap, ignoring the extreme tails
    lo_i, hi_i = max(1, int(n * 0.01)), int(n * 0.99)
    seg = v[lo_i:hi_i].clamp_min(1e-8)
    ratios = seg[1:] / seg[:-1]
    j = int(ratios.argmax())
    gap_lo, gap_hi, gap = float(seg[j]), float(seg[j + 1]), float(ratios[j])
    frac_below = float((v < gap_hi).float().mean())

    print(f"\n  largest multiplicative gap: {gap_lo:.4f} -> {gap_hi:.4f}  ({gap:.2f}x)")
    print(f"  {100 * frac_below:.1f}% of crops fall below it")

    if gap < 2.0:
        # No gap has TWO very different causes and they must not be reported
        # the same way.  If the whole distribution sits far above the floor,
        # there is no noise cluster because every crop genuinely contains drops
        # -- the floor is simply never reached, which is the safe outcome.  If
        # the distribution straddles or sits below the floor, the target is not
        # separable and something is actually wrong.
        below = 100 * float((v < MASK_FLOOR).float().mean())
        headroom = float(v[0]) / MASK_FLOOR
        print(f"\n  no bimodal gap (largest jump {gap:.2f}x < 2x).")
        if headroom >= 2.0:
            print(f"  -> BENIGN. The quietest crop is {float(v[0]):.4f}, "
                  f"{headroom:.1f}x above MASK_FLOOR = {MASK_FLOOR}.")
            print(f"     Every crop on this split contains drops, so there is no")
            print(f"     noise cluster to separate. The floor is INERT here "
                  f"({below:.1f}% of crops below it)")
            print(f"     and cannot amplify anything. No change needed.")
            print(f"     NOTE this does not validate the floor for splits that DO")
            print(f"     contain drop-free regions -- re-run on those.")
        else:
            print(f"  !! NOT BENIGN. The quietest crop ({float(v[0]):.4f}) is only")
            print(f"     {headroom:.2f}x the floor, and {below:.1f}% of crops fall")
            print(f"     below it. The mask target is not cleanly separable.")
            print(f"     Check that Blur/ is the real intermediate image and not a")
            print(f"     copy of Clear/ before running Stage 0.")
        return None

    rec = gap_hi / 2.0
    print(f"\n  RECOMMENDED MASK_FLOOR = {rec:.3f}"
          f"   (worst sub-gap crop -> {gap_lo / rec:.3f}; faintest above-gap "
          f"crop {gap_hi:.3f} still >> floor)")
    print(f"  CURRENT   MASK_FLOOR = {MASK_FLOOR}")
    if MASK_FLOOR > gap_hi:
        print(f"  !! CURRENT FLOOR IS TOO HIGH -- it sits ABOVE the faintest real")
        print(f"     drop ({gap_hi:.4f}), so genuine drops are being suppressed.")
    elif MASK_FLOOR < gap_lo:
        print(f"  !! CURRENT FLOOR IS TOO LOW -- noise up to {gap_lo:.4f} is being")
        print(f"     amplified to {gap_lo / MASK_FLOOR:.2f}, training Phi_M to "
              f"hallucinate drops.")
    else:
        print("  -> current floor sits INSIDE the empty gap: correct, no change needed.")
    return rec


def measure_real_uav(root: str, n_images: int = 200, crop: int = 128,
                     crops_per_image: int = 8, seed: int = 0):
    """Measure the mask floor on UAV-Rain1k paired data.

    UAV-Rain1k layout is ``<root>/train/input/`` + ``<root>/train/target/``
    with no scene subfolders and no Blur intermediate.  The mask target is
    ``|input - target|``.
    """
    import random
    import os
    from ..data.raindrop_clarity import MASK_FLOOR

    input_dir = os.path.join(root, "train", "input")
    target_dir = os.path.join(root, "train", "target")
    if not os.path.isdir(input_dir) or not os.path.isdir(target_dir):
        print(f"  !! expected {input_dir} and {target_dir} to exist")
        return None

    IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")
    files = sorted(f for f in os.listdir(input_dir)
                   if f.lower().endswith(IMG_EXT)
                   and os.path.exists(os.path.join(target_dir, f)))
    if not files:
        print(f"  !! no paired images found under {root}/train/")
        return None

    rng = random.Random(seed)
    rng.shuffle(files)
    files = files[:n_images]

    maxima = []
    for k, f in enumerate(files, 1):
        xt = _load(os.path.join(input_dir, f))
        x0 = _load(os.path.join(target_dir, f))
        raw = raw_mask(xt[None], x0[None])[0, 0]
        H, W = raw.shape
        if H < crop or W < crop:
            maxima.append(float(raw.max()))
            continue
        for _ in range(crops_per_image):
            y = rng.randint(0, H - crop)
            x = rng.randint(0, W - crop)
            maxima.append(float(raw[y:y + crop, x:x + crop].max()))
        if k % 50 == 0:
            print(f"    {k}/{len(files)} images")

    v = torch.tensor(sorted(maxima))
    n = v.numel()
    print(f"\n  {n:,} crops of {crop}px from {len(files)} images under {root}")
    print("  percentiles of per-crop max |input - target|:")
    for p in (1, 5, 10, 25, 50, 75, 95, 99):
        print(f"    p{p:<3d} {float(v[min(n - 1, int(n * p / 100))]):.4f}")
    print(f"    min  {float(v[0]):.4f}      max  {float(v[-1]):.4f}")

    lo_i, hi_i = max(1, int(n * 0.01)), int(n * 0.99)
    seg = v[lo_i:hi_i].clamp_min(1e-8)
    ratios = seg[1:] / seg[:-1]
    j = int(ratios.argmax())
    gap_lo, gap_hi, gap = float(seg[j]), float(seg[j + 1]), float(ratios[j])
    frac_below = float((v < gap_hi).float().mean())

    print(f"\n  largest multiplicative gap: {gap_lo:.4f} -> {gap_hi:.4f}  ({gap:.2f}x)")
    print(f"  {100 * frac_below:.1f}% of crops fall below it")

    if gap < 2.0:
        below = 100 * float((v < MASK_FLOOR).float().mean())
        headroom = float(v[0]) / MASK_FLOOR
        print(f"\n  no bimodal gap (largest jump {gap:.2f}x < 2x).")
        if headroom >= 2.0:
            print(f"  -> BENIGN. The quietest crop is {float(v[0]):.4f}, "
                  f"{headroom:.1f}x above MASK_FLOOR = {MASK_FLOOR}.")
            print(f"     Every crop on this split contains rain, so there is no")
            print(f"     noise cluster to separate. The floor is INERT here "
                  f"({below:.1f}% of crops below it)")
            print(f"     and cannot amplify anything. No change needed.")
        else:
            print(f"  !! NOT BENIGN. The quietest crop ({float(v[0]):.4f}) is only")
            print(f"     {headroom:.2f}x the floor, and {below:.1f}% of crops fall")
            print(f"     below it. The mask target is not cleanly separable.")
        return None

    rec = gap_hi / 2.0
    print(f"\n  RECOMMENDED MASK_FLOOR = {rec:.3f}"
          f"   (worst sub-gap crop -> {gap_lo / rec:.3f}; faintest above-gap "
          f"crop {gap_hi:.3f} still >> floor)")
    print(f"  CURRENT   MASK_FLOOR = {MASK_FLOOR}")
    if MASK_FLOOR > gap_hi:
        print(f"  !! CURRENT FLOOR IS TOO HIGH -- it sits ABOVE the faintest real"
              f"     drop ({gap_hi:.4f}), so genuine drops are being suppressed.")
    elif MASK_FLOOR < gap_lo:
        print(f"  !! CURRENT FLOOR IS TOO LOW -- noise up to {gap_lo:.4f} is being"
              f"     amplified to {gap_lo / MASK_FLOOR:.2f}, training Phi_M to "
              f"hallucinate drops.")
    else:
        print("  -> current floor sits INSIDE the empty gap: correct, no change needed.")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Derive MASK_FLOOR from data. Run this BEFORE Stage 0.")
    ap.add_argument("--data", default=None,
                    help="dataset root containing Drop/ Blur/ Clear/ (Raindrop "
                         "Clarity) or train/input + train/target (UAV-Rain1k). "
                         "Omit to run on fixtures.")
    ap.add_argument("--config", default=None,
                    help="read dataset path from this YAML instead")
    ap.add_argument("--n-images", type=int, default=200)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--crops-per-image", type=int, default=8)
    a = ap.parse_args()

    root = a.data
    dataset_type = "raindrop_clarity"
    if root is None and a.config:
        import yaml
        with open(a.config) as fh:
            cfg = yaml.safe_load(fh) or {}
        dataset_type = cfg.get("dataset_type", "raindrop_clarity")
        if dataset_type == "uav_rain1k":
            root = cfg.get("data_root")
        else:
            roots = cfg.get("roots") or []
            if roots:
                root = roots[0]["path"]

    if root:
        if dataset_type == "uav_rain1k":
            # UAV-Rain1k has paired structure: train/input + train/target
            # Construct a RaindropClarity-compatible view by treating the
            # paired images as if Blur == Clear == target.
            print(f"\n=== mask floor, measured on UAV-Rain1k data: {root} ===")
            measure_real_uav(root, a.n_images, a.crop, a.crops_per_image)
        else:
            print(f"\n=== mask floor, measured on REAL data: {root} ===")
            measure_real(root, a.n_images, a.crop, a.crops_per_image)
    else:
        from ..data.fixtures import make_drop_free_crop, make_sample, CATEGORIES
        print("\n=== mask floor, measured on FIXTURES ===")
        print("    (pass --data <dir> or --config <yaml> to measure real data)")
        def gen():
            for s in range(40):
                xt, b0 = make_drop_free_crop(64, 64, seed=s); yield xt, b0, False
            for s in range(40):
                smp = make_sample(64, 64, CATEGORIES[s % 4], seed=100 + s)
                yield smp.x_tilde, smp.x0, True
        measure(gen(), n=80)
