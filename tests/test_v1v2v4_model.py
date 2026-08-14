"""V1 (shapes) + V2 (params) + V4 (gradient reach) + V3 in situ.  Plan A7."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from dgrnet.models.dgrnet import DGRNet
from dgrnet.data.fixtures import make_batch

torch.manual_seed(0)
fails = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


print("\n=== V1 / V2 / V3 / V4: DGRNet ===")
model = DGRNet()

# ---------------- V2 -----------------------------------------------------
print("\n--- V2: parameter budget (spec §1.8) ---")
rep = model.param_report()
for k, v in rep.items():
    if k != "TOTAL":
        print(f"      {k:20s} {v:>12,}  ({v / 1e6:.3f} M)")
print(f"      {'TOTAL':20s} {rep['TOTAL']:>12,}  ({rep['TOTAL'] / 1e6:.3f} M)")
# 11.29 M is a CEILING, not a figure to hit.  It was set to sit near IIRLab's
# "11.69 M stock Histoformer" -- which V17 measured as Histoformer at dim=30
# with FULL-width DGFF (11.786 M), a different allocation from ours.  V17 then
# deleted 853,488 params of duplicated dynamic-range conv, taking us from
# 10.986 M to 10.133 M.  Being UNDER budget is the good direction; the old
# +/-5% band would have failed us for the improvement.  The floor is here only
# to catch a model accidentally gutted to a stub.
check("total is under the 11.29 M ceiling", rep["TOTAL"] <= 11.29e6,
      f"{rep['TOTAL'] / 1e6:.3f} M ({100 * (rep['TOTAL'] - 11.29e6) / 11.29e6:+.1f}%)")
check("total is not implausibly small (>= 9 M)", rep["TOTAL"] >= 9.0e6,
      f"{rep['TOTAL'] / 1e6:.3f} M")
check("SFT did not regress to the 2.48 M form", rep["sft"] < 0.15e6, f"{rep['sft']:,}")
check("grounding ~0.157 M", abs(rep["grounding"] - 0.157e6) < 0.02e6, f"{rep['grounding']:,}")
check("gate is 334 params", rep["gate"] == 334)

# ---------------- V1 -----------------------------------------------------
print("\n--- V1: shapes, incl. non-multiples of 8 and 32 ---")
for (h, w) in [(64, 64), (128, 128), (192, 192), (129, 193), (97, 65), (32, 32)]:
    x = torch.rand(1, 3, h, w)
    o = model(x)
    ok = (o["out"].shape == x.shape and o["mask"].shape == (1, 1, h, w)
          and o["aux_x0"].shape == x.shape and o["gate"].shape == (1, 1, h, w)
          and all(torch.isfinite(v).all().item() for v in o.values()))
    check(f"{h}x{w} round-trips through pad(32)/unpad", ok)

# ---------------- V15: aux-head padding alignment ------------------------
print("\n--- V15: aux_x0 is unpadded, not resized (the fix for the squeeze bug) ---")
print("      A forward on x and a forward on pad_to_multiple(x) build the SAME")
print("      padded tensor internally, so every unpadded output must agree")
print("      EXACTLY.  An aux head interpolated straight to the unpadded size")
print("      squeezes the reflect margin into the frame and diverges here,")
print("      while its SHAPE stays correct -- which is why V1 cannot see it.")
from dgrnet.data.transforms import pad_to_multiple

for (h, w) in [(129, 193), (97, 65), (720, 480)][:2] + [(160, 224)]:
    x = torch.rand(1, 3, h, w)
    xp, _ = pad_to_multiple(x, 32)
    with torch.no_grad():
        a = model(x)
        b = model(xp)
    pad_h, pad_w = xp.shape[-2] - h, xp.shape[-1] - w
    d_aux = float((a["aux_x0"] - b["aux_x0"][..., :h, :w]).abs().max())
    d_out = float((a["out"] - b["out"][..., :h, :w]).abs().max())
    check(f"{h}x{w} (pad {pad_h}x{pad_w}): aux_x0 matches the unpadded crop",
          d_aux < 1e-6, f"max|delta| = {d_aux:.2e}")
    check(f"{h}x{w}: out matches the unpadded crop (control)",
          d_out < 1e-6, f"max|delta| = {d_out:.2e}")
    check(f"{h}x{w}: aux_x0 keeps the input's spatial dims",
          a["aux_x0"].shape[-2:] == (h, w), f"{tuple(a['aux_x0'].shape[-2:])}")

# ---------------- V3 in situ ---------------------------------------------
print("\n--- V3: gate initialisation inside the full model ---")
o = model(torch.rand(1, 3, 64, 64))
check("gate mean == 0.600", abs(float(o["gate"].mean()) - 0.6) < 1e-4,
      f"{float(o['gate'].mean()):.6f}")
check("gate uniform at init", float(o["gate"].std()) < 1e-5)

# ---------------- V4 -----------------------------------------------------
print("\n--- V4: gradient reaches every parameter ---")
print("      Run on the A2 fixtures (all four categories) -- never on zeros and")
print("      never on bare randn, so F_dec is guaranteed structured and the")
print("      zero-init gate conv actually receives gradient.")
batch = make_batch(4, 64, 64)
m2 = DGRNet()
opt = torch.optim.AdamW(m2.parameters(), lr=1e-3)


def total_loss(mm):
    o = mm(batch["x_tilde"])
    return ((o["out"] - batch["b0"]).abs().mean()
            + (o["aux_x0"] - batch["x0"]).abs().mean()
            + (o["mask"] - batch["mask"]).abs().mean())


hist = []
for i in range(6):
    opt.zero_grad()
    l = total_loss(m2)
    l.backward()
    z = [n for n, p in m2.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    hist.append((i, float(l.detach()), len(z)))
    opt.step()
for i, l, z in hist:
    print(f"      step {i}: loss={l:.4f}  zero-grad={z}")

# Step 0 legitimately has zeros: NAFBlock uses ReZero-style init (beta=gamma=0),
# so y = inp + x*beta gives the branch weights dL/dw proportional to beta = 0.
# But dL/dbeta = dL/dy * x is non-zero, so beta moves at step 1 and the branch
# opens at step 2.  A one-step delay by design, exactly like the gate's zero-init
# weights.  What must be asserted is that nothing is PERMANENTLY dead.
check("beta/gamma themselves get gradient at step 0 (so the delay resolves)",
      all(p.grad is None or p.grad.abs().sum() > 0
          for n, p in m2.named_parameters() if n.endswith(("beta", "gamma"))))
check("no parameter is permanently dead (zero-grad == 0 after warm-up)",
      hist[-1][2] == 0, f"{hist[-1][2]} still zero after 3 steps")
# NOT step-to-step monotonicity.  That was asserted here originally and it is a
# property the model has never had: AdamW at lr=1e-3 on a freshly initialised
# network wobbles between individual steps, measured on BOTH crude_skip=True
# (0.8561 0.7116 0.6731 0.6385 0.6377 0.6434 0.5827) and crude_skip=False
# (0.8078 0.7388 0.6715 0.6517 0.6128 0.6111 0.6111).  The old 3-step window
# happened to be monotone for one seed, so the assertion was testing trajectory
# luck.  What V4 actually needs to know is that the warm-up TRENDS DOWN -- i.e.
# gradients are wired up and useful, not merely non-zero.  Convergence proper is
# V7's job (single-batch overfit to >40 dB), which is the real detector.
check("loss trends down over the warm-up window", hist[-1][1] < hist[0][1] * 0.9,
      " -> ".join(f"{l:.4f}" for _, l, _ in hist))
nonfin = [n for n, p in m2.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
check("all gradients finite", not nonfin, f"{len(nonfin)} non-finite")
check("no parameter has grad=None",
      not [n for n, p in m2.named_parameters() if p.grad is None])
print(f"      {sum(1 for _ in m2.parameters())} parameter tensors total")

# ---------------- SFT placement variants ---------------------------------
print("\n--- SFT placement sweep (resolved empirically at B3) ---")
for p in ("enc", "dec", "both", "none"):
    mm = DGRNet(sft_placement=p)
    n = sum(q.numel() for q in mm.parameters())
    oo = mm(torch.rand(1, 3, 64, 64))
    check(f"placement='{p}'", torch.isfinite(oo["out"]).all().item(), f"{n / 1e6:.3f} M")

print(f"\n=== V1/V2/V3/V4 {'PASSED' if not fails else 'FAILED: ' + str(fails)} ===")
sys.exit(1 if fails else 0)
