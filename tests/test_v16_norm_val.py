"""V16: the InstanceNorm option + the challenge-protocol validation pass.

Both were ported from the MSDT/Rain-SVNIT variant.  What each check defends:

  norm    -- that 'instance' actually does the thing it was ported FOR, i.e.
             removes a per-image brightness offset.  A swap that merely returns
             a differently-shaped-but-equivalent tensor would pass every shape
             test and buy nothing; only a mechanism check catches that.
  validate-- that the score is the leaderboard expression, that it runs on the
             weights the gate is specified on, and that the batch_size=1
             requirement is enforced rather than assumed.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader

from dgrnet.data.fixtures import CATEGORIES  # noqa: F401  (import sanity)
from dgrnet.data.raindrop_clarity import FixtureDataset, RaindropClarity
from dgrnet.data.transforms import collate
from dgrnet.models.blocks.htb import HistogramTransformerBlock, make_norm
from dgrnet.models.dgrnet import DGRNet
from dgrnet.train.engine import validate

torch.manual_seed(0)
fails = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ==========================================================================
print("\n=== V16a: norm = 'layer' | 'instance' ===")

print("\n--- make_norm ---")
check("make_norm('layer') is LayerNorm2d",
      type(make_norm(16, "layer")).__name__ == "LayerNorm2d")
check("make_norm('instance') is InstanceNorm2d",
      type(make_norm(16, "instance")).__name__ == "InstanceNorm2d")
check("make_norm('instance') is affine",
      make_norm(16, "instance").affine is True)
try:
    make_norm(16, "batch")
    check("make_norm rejects unknown kind", False, "no raise")
except ValueError:
    check("make_norm rejects unknown kind", True)

# Same parameter count -- InstanceNorm2d(affine=True) has weight+bias of size C,
# exactly like LayerNorm2d.  If this ever diverges, the budget in
# tools/count_params silently shifts when the option is flipped.
check("layer and instance have identical param counts",
      n_params(make_norm(64, "layer")) == n_params(make_norm(64, "instance")) == 128,
      f"{n_params(make_norm(64, 'layer'))} vs {n_params(make_norm(64, 'instance'))}")

# ---- THE MECHANISM CHECK -------------------------------------------------
# The argument for porting this is Day/Night illumination shift -- but the naive
# version of that claim is FALSE and this pins down the true one.
#
#   uniform offset (x + 0.7):  BOTH norms are invariant.  LayerNorm2d's per-pixel
#       mean shifts by the same constant and cancels.  A test using this would
#       pass for both and prove nothing about the port.
#   per-channel affine (g[c]*x + a[c]):  only InstanceNorm2d is invariant.  This
#       is the real day/night difference -- colour cast plus per-channel contrast,
#       not uniform dimming.
print("\n--- illumination invariance (the reason it was ported) ---")
x = torch.rand(2, 32, 16, 16)
nm_i, nm_l = make_norm(32, "instance").eval(), make_norm(32, "layer").eval()

d_i = (nm_i(x + 0.7) - nm_i(x)).abs().max().item()
d_l = (nm_l(x + 0.7) - nm_l(x)).abs().max().item()
check("uniform +0.7 offset: BOTH norms invariant (so this proves nothing)",
      d_i < 1e-3 and d_l < 1e-3, f"instance={d_i:.6f} layer={d_l:.6f}")

g = torch.rand(1, 32, 1, 1) * 1.5 + 0.5             # per-channel gain  in [0.5, 2.0]
a = torch.rand(1, 32, 1, 1) * 0.8 - 0.4             # per-channel offset in [-0.4, 0.4]
x_cast = g * x + a                                  # a colour-cast 'night' frame
d_i = (nm_i(x_cast) - nm_i(x)).abs().max().item()
d_l = (nm_l(x_cast) - nm_l(x)).abs().max().item()
check("per-channel affine: instance IS invariant", d_i < 1e-3, f"max|delta|={d_i:.6f}")
check("per-channel affine: layer is NOT invariant", d_l > 1e-2, f"max|delta|={d_l:.6f}")

print("\n--- HTB and DGRNet accept the option ---")
for kind in ("layer", "instance"):
    blk = HistogramTransformerBlock(36, 1, norm=kind)
    y = blk(torch.rand(2, 36, 32, 32))
    check(f"HTB norm='{kind}' shape + finite",
          y.shape == (2, 36, 32, 32) and torch.isfinite(y).all().item())

small = dict(width=8, enc_blocks=(1, 1, 1), latent_blocks=1, dec_blocks=(1, 1, 1),
             heads=(1, 2, 4, 8), grounding_width=16)
models = {k: DGRNet(norm=k, **small).eval() for k in ("layer", "instance")}
check("DGRNet param count unchanged by norm choice",
      n_params(models["layer"]) == n_params(models["instance"]),
      f"{n_params(models['layer']):,}")

xb = torch.rand(2, 3, 64, 64)
for kind, m in models.items():
    with torch.no_grad():
        out = m(xb)
    check(f"DGRNet norm='{kind}' forward: keys + shapes",
          set(out) == {"out", "aux_x0", "mask", "gate", "t_raw"}
          and out["out"].shape == xb.shape and out["mask"].shape == (2, 1, 64, 64))
    check(f"DGRNet norm='{kind}' forward finite",
          all(torch.isfinite(v).all().item() for v in out.values()))

# The decoder must stay on LayerNorm2d whatever `norm` says -- see the comment in
# dgrnet/models/dgrnet.py.  Checking the type directly, not the docstring.
dec_norms = {type(models["instance"].decoders[0][0].norm1).__name__}
check("NAFBlock decoder keeps LayerNorm2d under norm='instance'",
      dec_norms == {"LayerNorm2d"}, str(dec_norms))
enc_norms = {type(models["instance"].encoders[0][0].norm1).__name__}
check("encoder HTB does switch under norm='instance'",
      enc_norms == {"InstanceNorm2d"}, str(enc_norms))


# ==========================================================================
print("\n=== V16b: validate() -- challenge-protocol score ===")

model = models["layer"]
ds = FixtureDataset(n=8, size=64)
dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)

m = validate(model, dl, "cpu", lpips_metric=None)
check("validate returns all keys",
      set(m) == {"psnr", "ssim", "lpips", "score", "n"}, str(sorted(m)))
check("validate saw every sample", m["n"] == len(ds), f"n={m['n']} of {len(ds)}")
check("validate metrics finite", all(
    isinstance(v, float) and torch.isfinite(torch.tensor(v)) for k, v in m.items()
    if k != "n"), f"psnr={m['psnr']:.3f} ssim={m['ssim']:.3f}")
check("psnr in a sane range", 0.0 < m["psnr"] < 100.0, f"{m['psnr']:.4f}")
check("ssim in [-1, 1]", -1.0 <= m["ssim"] <= 1.0, f"{m['ssim']:.4f}")

# THE score formula -- PSNR + 10*SSIM - 5*LPIPS, the fitted one that reproduces
# the published leaderboard (see dgrnet/eval/metrics.py).  Not 10*PSNR.
want = m["psnr"] + 10.0 * m["ssim"] - 5.0 * m["lpips"]
check("score == psnr + 10*ssim - 5*lpips", abs(m["score"] - want) < 1e-9,
      f"{m['score']:.6f} vs {want:.6f}")
check("lpips=0 when no metric supplied", m["lpips"] == 0.0)

# max_batches caps the pass without changing the averaging
m3 = validate(model, dl, "cpu", lpips_metric=None, max_batches=3)
check("max_batches caps the pass", m3["n"] == 3, f"n={m3['n']}")

# batch_size != 1 must raise, not silently mis-average the final short batch
try:
    validate(model, DataLoader(ds, batch_size=4, collate_fn=collate), "cpu")
    check("validate rejects batch_size != 1", False, "no raise")
except AssertionError:
    check("validate rejects batch_size != 1", True)

# train/eval state must be restored -- validating mid-run must not leave the
# model in eval() and silently disable gradient checkpointing for the rest.
model.train()
validate(model, dl, "cpu", lpips_metric=None, max_batches=1)
check("validate restores model.training=True", model.training is True)
model.eval()
validate(model, dl, "cpu", lpips_metric=None, max_batches=1)
check("validate restores model.training=False", model.training is False)

# A perfect prediction must score exactly: psnr is capped by the 1e-12 clamp in
# metrics.py, ssim -> 1.  This is the end-to-end sanity of the metric wiring.
from dgrnet.eval.metrics import evaluate  # noqa: E402

tgt = torch.rand(1, 3, 64, 64)
perfect = evaluate(tgt, tgt)
check("identical images -> ssim ~ 1", abs(perfect["ssim"] - 1.0) < 1e-4,
      f"{perfect['ssim']:.6f}")
check("identical images -> very high psnr", perfect["psnr"] > 100.0,
      f"{perfect['psnr']:.2f} dB")


# ==========================================================================
print("\n=== V16c: scene-level train/val split ===")

ROOTS = [{"name": "night", "path": "Dataset/Night_RainDrop_Train"}]
if not os.path.isdir(ROOTS[0]["path"]):
    print("  [SKIP] Dataset/ absent -- split check needs real scene folders")
else:
    kw = dict(roots=ROOTS, patch_size=64, seed=42, val_frac=0.5)
    tr = RaindropClarity(train=True, split="train", **kw)
    va = RaindropClarity(train=False, split="val", **kw)
    al = RaindropClarity(train=True, split="all", **kw)

    s_tr = set(s["scene_id"] for s in tr.samples)
    s_va = set(s["scene_id"] for s in va.samples)
    check("train and val share NO scene", s_tr.isdisjoint(s_va),
          f"train={sorted(s_tr)} val={sorted(s_va)}")
    check("split partitions the whole set",
          len(tr) + len(va) == len(al), f"{len(tr)} + {len(va)} == {len(al)}")
    check("both sides non-empty", len(tr) > 0 and len(va) > 0)
    # Deterministic: a second construction must hold out the same scenes, or the
    # train and val instances would not partition consistently.
    check("split is deterministic for a fixed seed",
          set(s["scene_id"] for s in RaindropClarity(train=False, split="val", **kw)
              .samples) == s_va)
    check("val split returns FULL frames (no crop)",
          va[0]["x_tilde"].shape[-2:] != (64, 64),
          f"{tuple(va[0]['x_tilde'].shape)}")


# ==========================================================================
print(f"\n{'=' * 60}")
if fails:
    print(f"FAILED {len(fails)}: " + ", ".join(fails))
    sys.exit(1)
print("V16 ALL PASS")
