"""Micro-verification: the whole pipeline on REAL Raindrop Clarity data, CPU only.

    dataloader -> forward -> loss -> backward -> optimizer.step()

This is NOT an accuracy test.  Five iterations on a dozen 128 px crops proves the
pipeline is computationally sound end to end on real .png files -- shapes, dtypes,
the SFT alignment assertion, DHSA's bin divisibility, finite losses, live
gradients, a real optimizer step.  Whether the model is any good is Gate 1's
question and needs a GPU.

    python tests/micro_train_test.py

Forced fp32 / no AMP / no gradient checkpointing: this box has no CUDA, and a
precision artefact must never be confusable with a structural fault (same reason
V7 forces fp32).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from dgrnet.data.raindrop_clarity import (MASK_FLOOR, RaindropClarity, raw_mask)
from dgrnet.data.transforms import collate
from dgrnet.losses.composite import DGRLoss
from dgrnet.models.dgrnet import DGRNet
from dgrnet.train.engine import Engine, EngineConfig, set_seed
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "Dataset", "Night_RainDrop_Train")
PATCH, STEPS, N_IMAGES = 128, 5, 12

fails = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


print("\n" + "=" * 72)
print("MICRO-VERIFICATION -- real Raindrop Clarity data, CPU, fp32")
print("=" * 72)
set_seed(0)

# ---------------------------------------------------------------- dataloader
if not os.path.isdir(DATA):
    print(f"\n  SKIPPED: no dataset at {DATA}")
    print("  This suite verifies the pipeline against REAL data; the Phase A")
    print("  ladder (V1-V15) needs no data and covers correctness on fixtures.")
    sys.exit(0)

print("\n--- 1. dataloader on real .png files ---")
check("dataset directory exists", os.path.isdir(DATA), DATA)

ds = RaindropClarity(
    roots=[{"name": "night", "path": DATA,
            "drop_dir": "Drop", "blur_dir": "Blur", "clear_dir": "Clear"}],
    patch_size=PATCH, train=True,
    cache_path=os.path.join(ROOT, "runs", "mask_scales_micro.json"),
    limit=N_IMAGES)

check(f"indexed {N_IMAGES} real samples", len(ds) == N_IMAGES, f"len = {len(ds)}")
check("mask scales precomputed and cached for every sample",
      len(ds.scale_cache) >= len(ds), f"{len(ds.scale_cache)} entries")
check("cache file written",
      os.path.exists(os.path.join(ROOT, "runs", "mask_scales_micro.json")))

# Drop -> x~, Blur -> x0, Clear -> b0.  Asserted, not assumed: swapping Blur and
# Clear here would poison the mask target AND the aux head with no error.
s0 = ds.samples[0]
check("x~ comes from Drop/", os.sep + "Drop" + os.sep in s0["x_tilde"])
check("x0 comes from Blur/  (NOT Clear -- see the config comment)",
      os.sep + "Blur" + os.sep in s0["x0"])
check("b0 comes from Clear/", os.sep + "Clear" + os.sep in s0["b0"])
check("these are triplets, so x0 != b0", s0["is_triplet"])

item = ds[0]
print(f"      category = {item['category']}   scene = {item['scene_id']}")
check("x~ shape", tuple(item["x_tilde"].shape) == (3, PATCH, PATCH),
      f"{tuple(item['x_tilde'].shape)}")
check("x0, b0, mask shapes",
      tuple(item["x0"].shape) == (3, PATCH, PATCH)
      and tuple(item["b0"].shape) == (3, PATCH, PATCH)
      and tuple(item["mask"].shape) == (1, PATCH, PATCH))
check("pixels in [0,1] and finite",
      float(item["x_tilde"].min()) >= 0 and float(item["x_tilde"].max()) <= 1
      and torch.isfinite(item["x_tilde"]).all().item())
check("x0 differs from b0 on a raindrop-focused triplet",
      float((item["x0"] - item["b0"]).abs().mean()) > 1e-4,
      f"mean|x0-b0| = {float((item['x0'] - item['b0']).abs().mean()):.5f}")

# ---- the mask target, on real data -----------------------------------------
print("\n--- 2. mask target from |Drop - Blur| (real data) ---")
S = ds.scale_cache[s0["x_tilde"]]
print(f"      full-image scale S = {S:.4f}   (MASK_FLOOR = {MASK_FLOOR}, inert here)")
check("real full-image S sits far above the floor, so the floor never engages",
      S > MASK_FLOOR * 4, f"{S:.4f} >> {MASK_FLOOR}")

bg = float((item["mask"] < 0.1).float().mean())
print(f"      {100 * bg:.1f}% of mask pixels < 0.1")
check("mask is sparse / bimodal, not saturated (spec §8 check 5)", bg > 0.5,
      f"{100 * bg:.1f}% background mass")

# the failure mode the Blur->x0 mapping exists to prevent
from dgrnet.data.raindrop_clarity import _load, normalise_mask
d_, b_, c_ = _load(s0["x_tilde"]), _load(s0["x0"]), _load(s0["b0"])
m_blur = normalise_mask(raw_mask(d_, b_), float(raw_mask(d_, b_).max()))
m_clear = normalise_mask(raw_mask(d_, c_), float(raw_mask(d_, c_).max()))
bg_blur = float((m_blur < 0.1).float().mean())
bg_clear = float((m_clear < 0.1).float().mean())
print(f"      |Drop-Blur|  -> {100 * bg_blur:.1f}% background   <- what we use")
print(f"      |Drop-Clear| -> {100 * bg_clear:.1f}% background   <- would also light up defocus")
check("using Blur gives a sparser mask than using Clear would",
      bg_blur > bg_clear, f"{100 * bg_blur:.1f}% vs {100 * bg_clear:.1f}%")

# ---------------------------------------------------------------- the loop
print("\n--- 3. five-iteration training loop (batch 1, fp32, no AMP, no ckpt) ---")
dl = DataLoader(ds, batch_size=1, shuffle=True, num_workers=0,
                collate_fn=collate, drop_last=True)

model = DGRNet(use_checkpoint=False)
n_par = sum(p.numel() for p in model.parameters())
print(f"      model: {n_par:,} params ({n_par / 1e6:.3f} M)")
crit = DGRLoss()
eng = Engine(model, crit, EngineConfig(lr=1e-4, amp=False, use_checkpoint=False,
                                       total_steps=STEPS), "cpu")
print(f"      optimizer groups: "
      + ", ".join(f"{g['name']} x{g['lr_scale']}" for g in eng.opt.param_groups))

w0 = model.gate.conv.bias.detach().clone()
losses, it = [], iter(dl)
for i in range(STEPS):
    try:
        batch = next(it)
    except StopIteration:
        it = iter(dl)
        batch = next(it)

    terms, stepped = eng.train_micro_batch(batch, accum=1)
    losses.append(terms["total"])
    print(f"      step {i + 1}/{STEPS}  loss={terms['total']:.6f}  "
          f"char={terms['char']:.4f} log={terms['log']:.4f} ssim={terms['ssim']:.4f} "
          f"fft={terms['fft']:.4f} aux={terms['aux']:.4f} mask={terms['mask']:.4f}"
          f"  {'[opt.step]' if stepped else ''}")
    check(f"step {i + 1} loss is finite",
          torch.isfinite(torch.tensor(terms["total"])).item(), f"{terms['total']:.6f}")

check(f"all {STEPS} optimizer steps taken", eng.step == STEPS, f"step = {eng.step}")
check("EMA updated once per optimizer step", eng.ema.n_updates == STEPS,
      f"{eng.ema.n_updates} updates")
w1 = model.gate.conv.bias.detach()
check("weights actually moved", not torch.equal(w0, w1),
      f"gate bias {float(w0[0]):.6f} -> {float(w1[0]):.6f}")
check("every loss term finite across all steps",
      all(torch.isfinite(torch.tensor(l)).item() for l in losses))
check("no parameter carries a non-finite gradient",
      not [n for n, p in model.named_parameters()
           if p.grad is not None and not torch.isfinite(p.grad).all()])

# ---------------------------------------------------------------- full-res
print("\n--- 4. native 720x480 forward (pad-to-32 on real geometry) ---")
full = _load(s0["x_tilde"]).unsqueeze(0)
model.eval()
with torch.no_grad():
    o = model(full)
print(f"      input {tuple(full.shape[-2:])} -> padded to "
      f"{(full.shape[-2] + 31) // 32 * 32}x{(full.shape[-1] + 31) // 32 * 32} internally")
check("720x480 forward returns the native resolution",
      o["out"].shape == full.shape, f"{tuple(o['out'].shape)}")
check("aux_x0 also returns native resolution (V15's fix, on real geometry)",
      o["aux_x0"].shape == full.shape, f"{tuple(o['aux_x0'].shape)}")
check("all outputs finite at 720x480",
      all(torch.isfinite(v).all().item() for v in o.values()))

print("\n" + "=" * 72)
if fails:
    print(f"MICRO-VERIFICATION FAILED: {fails}")
else:
    print("MICRO-VERIFICATION PASSED -- pipeline is computationally verified")
    print("end to end on real data.  Accuracy remains unproven; that is Gate 1.")
print("=" * 72)
sys.exit(1 if fails else 0)
