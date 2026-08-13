"""V6 -- loss term magnitudes, finiteness, and LoG noise-vs-edge behaviour."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from dgrnet.losses.terms import (CharbonnierLoss, LoGLoss, FFTLoss, MSSSIMLoss,
                                 PearsonLoss, MaskLoss, soft_dice)

torch.manual_seed(0)
fails = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


print("\n=== V6: loss terms ===")

B, H, W = 2, 64, 64
tgt = torch.rand(B, 3, H, W)
pred = (tgt + 0.05 * torch.randn_like(tgt)).clamp(0, 1)

terms = {
    "charbonnier": CharbonnierLoss(),
    "LoG":         LoGLoss(),
    "fft":         FFTLoss(),
    "ms_ssim":     MSSSIMLoss(),
    "pearson":     PearsonLoss(),
}
vals = {}
for n, fn in terms.items():
    v = fn(pred, tgt)
    vals[n] = float(v)
    check(f"{n} finite", torch.isfinite(v).all().item(), f"= {float(v):.6f}")
    check(f"{n} scalar", v.dim() == 0)

# Spec §8 check 7: catch a term that is off by a *units* error (1e6), not one
# that is deliberately a small regulariser.  FFT uses norm="ortho" so it is
# resolution-invariant across the curriculum, which makes it numerically small
# by construction -- see FFTLoss docstring.  Band is 3 orders of magnitude.
wts = {"charbonnier": 1.0, "LoG": 0.05, "fft": 0.01, "ms_ssim": 0.10, "pearson": 0.05}
wv = {k: vals[k] * wts[k] for k in vals}
tot = sum(wv.values())
print("  weighted:", {k: f"{v:.2e}" for k, v in wv.items()})
print("  share   :", {k: f"{100 * v / tot:.1f}%" for k, v in wv.items()})
lo, hi = min(wv.values()), max(wv.values())
check("no term off by a units error (<3 orders of magnitude)",
      hi / max(lo, 1e-12) < 1000, f"ratio = {hi / max(lo, 1e-12):.1f}")

# --- perfect prediction -> ~0 loss ---------------------------------------
# charbonnier and LoG both floor at eps=1e-3 by construction (sqrt(0+eps^2));
# LoG wraps CharbonnierLoss so it inherits the same floor.  A constant offset
# has zero gradient, so this is harmless -- but the tolerance must allow it.
print("\n--- identity (pred == target) ---")
for n, fn in terms.items():
    v = float(fn(tgt, tgt))
    tol = 2e-3 if n in ("charbonnier", "LoG") else 1e-4
    check(f"{n} ~0 on identity", abs(v) < tol, f"= {v:.2e}")

# --- LoG: isolates structural edges from sensor noise --------------------
print("\n--- LoG noise rejection (the reason for the Gaussian pre-smooth) ---")
flat = torch.full((1, 3, 64, 64), 0.5)
noisy = (flat + 0.02 * torch.randn_like(flat)).clamp(0, 1)      # pure sensor noise
# Dense structure: 4px stripes every 8px == 16 boundaries across 64 columns.
# A single boundary covers 1/64 of the image and is diluted away by the
# whole-image mean, which is what made the first version of this test
# meaningless -- it compared a sparse strong signal to a dense weak one.
edge = flat.clone()
for c0 in range(0, 64, 8):
    edge[:, :, :, c0:c0 + 4] = 0.9

log = LoGLoss()
raw = LoGLoss(ksize=1, sigma=1e-6)          # degenerate blur == raw Laplacian
n_log, n_raw = float(log(noisy, flat)), float(raw(noisy, flat))
e_log, e_raw = float(log(edge, flat)),  float(raw(edge, flat))
r_log, r_raw = e_log / max(n_log, 1e-9), e_raw / max(n_raw, 1e-9)

print(f"  noise response : LoG {n_log:.5f}   raw-Laplacian {n_raw:.5f}")
print(f"  edge  response : LoG {e_log:.5f}   raw-Laplacian {e_raw:.5f}")
print(f"  edge:noise     : LoG {r_log:.2f}x    raw-Laplacian {r_raw:.2f}x")
check("LoG suppresses noise vs raw Laplacian", n_log < n_raw, f"{n_log:.5f} < {n_raw:.5f}")
check("LoG still fires on structure", e_log > 3 * n_log, f"edge/noise = {r_log:.1f}x")
check("LoG improves edge:noise discriminability over raw Laplacian",
      r_log > 2 * r_raw, f"{r_log:.2f}x vs {r_raw:.2f}x  ({r_log / max(r_raw, 1e-9):.1f}x better)")

# --- soft_dice: no threshold, continuous targets -------------------------
print("\n--- soft_dice on continuous targets ---")
m = torch.rand(2, 1, 32, 32)
# On BINARY targets soft Dice reaches exactly 1 at a perfect match.
b = (m > 0.5).float()
check("dice(b,b) == 1 on binary target", abs(float(soft_dice(b, b)) - 1.0) < 1e-3,
      f"= {float(soft_dice(b, b)):.4f}")
# On CONTINUOUS targets it does NOT: f(t,t) = 2*sum(t^2)/(2*sum(t)) = E[t^2]/E[t],
# which is 1/3 / 1/2 = 0.667 for t~U(0,1).  That is the correct value, not a bug --
# soft Dice biases toward confident/binary masks, which is why it is paired with
# BCE (minimised at p==t).  What must hold is that self-match beats mismatch.
self_d = float(soft_dice(m, m))
other_d = float(soft_dice(torch.rand_like(m), m))
check("dice self-match beats mismatch (continuous)", self_d > other_d + 0.05,
      f"self {self_d:.4f} > other {other_d:.4f}  (analytic E[t^2]/E[t] = 0.667)")
check("dice in [0,1]", 0.0 <= self_d <= 1.0)
check("dice(0,x) ~ 0", float(soft_dice(torch.zeros_like(m), m)) < 0.1)
sparse = torch.zeros(1, 1, 32, 32); sparse[..., :2, :2] = 0.8   # sparse drops
check("dice finite on sparse mask", torch.isfinite(soft_dice(sparse, sparse)).item())
check("dice finite on all-zero mask (no NaN)",
      torch.isfinite(soft_dice(torch.zeros(1, 1, 8, 8), torch.zeros(1, 1, 8, 8))).item())

# --- MaskLoss ------------------------------------------------------------
ml = MaskLoss()
v = ml(torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32))
check("MaskLoss finite", torch.isfinite(v).item(), f"= {float(v):.4f}")
check("MaskLoss finite on all-zero target",
      torch.isfinite(ml(torch.rand(2, 1, 32, 32) * 1e-6, torch.zeros(2, 1, 32, 32))).item())

# --- gradient flows through every term -----------------------------------
print("\n--- gradient flow ---")
for n, fn in terms.items():
    p = pred.clone().requires_grad_(True)
    fn(p, tgt).backward()
    check(f"{n} grad non-zero & finite",
          p.grad is not None and p.grad.abs().sum() > 0 and torch.isfinite(p.grad).all())

# --- small / odd sizes ---------------------------------------------------
print("\n--- odd + small spatial sizes ---")
for (h, w) in [(32, 32), (17, 23), (129, 193)]:
    a, b = torch.rand(1, 3, h, w), torch.rand(1, 3, h, w)
    ok = all(torch.isfinite(fn(a, b)).all().item() for fn in terms.values())
    check(f"all terms finite at {h}x{w}", ok)

print(f"\n=== V6 {'PASSED' if not fails else 'FAILED: ' + str(fails)} ===")
sys.exit(1 if fails else 0)
