"""V7 (single-batch overfit) + V8 (determinism) + V9 (checkpoint equivalence). Plan A9."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from dgrnet.models.dgrnet import DGRNet
from dgrnet.losses.composite import DGRLoss
from dgrnet.train.engine import (Engine, EngineConfig, EMA, set_seed,
                                 STAGE1_CURRICULUM, phase_for_step)
from dgrnet.data.fixtures import make_batch

fails = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


def psnr(a, b):
    mse = torch.mean((a.clamp(0, 1) - b.clamp(0, 1)) ** 2)
    return float(10 * torch.log10(1.0 / mse.clamp_min(1e-12)))


print("\n=== V7 / V8 / V9: training engine ===")

# ---------------- loss ramp ----------------------------------------------
print("\n--- perceptual ramp lambda_p(t) ---")
crit = DGRLoss()
pts = [(0, 0.0), (29_999, 0.0), (30_000, 0.0), (40_000, 0.5), (50_000, 1.0), (90_000, 1.0)]
for s, exp in pts:
    got = crit.lambda_p(s)
    check(f"lambda_p({s:,}) == {exp}", abs(got - exp) < 1e-6, f"= {got:.3f}")
check("mask weight decays after 30k",
      crit.mask_weight(0) == 0.10 and crit.mask_weight(30_000) == 0.02)

# ---------------- curriculum ---------------------------------------------
print("\n--- Stage-1 curriculum (revised: 128/192/256, never 384) ---")
for s in (0, 79_999, 80_000, 149_999, 150_000, 199_999):
    ph = phase_for_step(s, STAGE1_CURRICULUM)
    print(f"      step {s:>7,} -> patch {ph.patch}, micro {ph.micro_batch}, "
          f"accum {ph.accum}, effective {ph.effective_batch}")
check("curriculum never exceeds 256 px",
      max(p.patch for p in STAGE1_CURRICULUM) == 256)
check("effective batch stays >= 8", min(p.effective_batch for p in STAGE1_CURRICULUM) >= 8)

# ---------------- V8: determinism ----------------------------------------
print("\n--- V8: determinism ---")


def run(seed, steps=3):
    set_seed(seed)
    m = DGRNet(use_checkpoint=False)
    e = Engine(m, DGRLoss(), EngineConfig(amp=False, use_checkpoint=False), "cpu")
    b = make_batch(2, 64, 64, seed=0)
    ls = []
    for _ in range(steps):
        t, _ = e.train_micro_batch(b, accum=1)
        ls.append(t["total"])
    return ls


a, b_ = run(42), run(42)
check("same seed -> identical losses (1e-6)",
      all(abs(x - y) < 1e-6 for x, y in zip(a, b_)),
      " ".join(f"{x:.6f}" for x in a))
c = run(7)
check("different seed -> different losses", abs(a[0] - c[0]) > 1e-8)

# ---------------- V9: gradient-checkpoint equivalence --------------------
print("\n--- V9: gradient checkpointing changes nothing ---")


def grads(use_ckpt):
    set_seed(123)
    m = DGRNet(use_checkpoint=use_ckpt)
    m.train()
    b = make_batch(2, 64, 64, seed=1)
    o = m(b["x_tilde"])
    loss, _ = DGRLoss()(o, b, step=0)
    loss.backward()
    gn = torch.norm(torch.stack([p.grad.norm() for p in m.parameters()
                                 if p.grad is not None]))
    return float(loss.detach()), float(gn)


l0, g0 = grads(False)
l1, g1 = grads(True)
check("loss identical with/without checkpointing", abs(l0 - l1) < 1e-4,
      f"{l0:.6f} vs {l1:.6f}  (delta {abs(l0 - l1):.2e})")
check("grad-norm identical with/without checkpointing", abs(g0 - g1) < 1e-4,
      f"{g0:.6f} vs {g1:.6f}  (delta {abs(g0 - g1):.2e})")
print("      (this is also the detector for an unstable sort: a non-stable")
print("       permutation would differ on the checkpoint recompute)")

# ---------------- EMA cadence -------------------------------------------
print("\n--- EMA cadence (spec §8 check 8) ---")
set_seed(0)
m = DGRNet(use_checkpoint=False)
e = Engine(m, DGRLoss(), EngineConfig(amp=False, use_checkpoint=False), "cpu")
b = make_batch(2, 64, 64)
for _ in range(4):
    e.train_micro_batch(b, accum=4)
check("4 micro-batches @ accum=4 -> exactly 1 optimizer step", e.step == 1, f"step = {e.step}")
check("EMA updated exactly once, not 4x", e.ema.n_updates == 1, f"n_updates = {e.ema.n_updates}")

# ---------------- Stage-0 fast path + param groups ------------------------
print("\n--- Stage-0 grounding_only path and the Phi_M LR/10 param groups ---")
set_seed(0)
m0 = DGRNet(use_checkpoint=False)
for n_, p_ in m0.named_parameters():
    p_.requires_grad_(n_.startswith("grounding"))
m0.grounding_only = True
b0_ = make_batch(2, 64, 64)

out0 = m0(b0_["x_tilde"])
check("grounding_only returns the mask alone (backbone not run)",
      set(out0) == {"mask"} and out0["mask"].shape == (2, 1, 64, 64), f"keys = {set(out0)}")

crit0 = DGRLoss(w_char=0.0, w_log=0.0, w_ssim=0.0, w_fft=0.0, w_aux=0.0, w_mask=1.0)
l0_, t0_ = crit0(out0, b0_, 0)
check("DGRLoss accepts a mask-only output (one loss class, not two)",
      torch.isfinite(l0_).item() and t0_["mask"] > 0, f"mask = {t0_['mask']:.4f}")
l0_.backward()
gr = [p for n_, p in m0.named_parameters() if n_.startswith("grounding")]
bb = [p for n_, p in m0.named_parameters() if not n_.startswith("grounding")]
check("Stage 0 puts gradient in Phi_M only",
      all(p.grad is not None and p.grad.abs().sum() > 0 for p in gr)
      and all(p.grad is None for p in bb),
      f"{len(gr)} grounding tensors live, {len(bb)} backbone tensors untouched")

# the LR ratio: it must survive the scheduler, which is where the old code failed
e0 = Engine(DGRNet(use_checkpoint=False), DGRLoss(),
            EngineConfig(lr=3e-4, amp=False, use_checkpoint=False,
                         grounding_lr_scale=0.1), "cpu")
names = [g.get("name") for g in e0.opt.param_groups]
check("optimizer has separate backbone / grounding groups",
      names == ["backbone", "grounding"], f"{names}")
r_init = e0.opt.param_groups[1]["lr"] / e0.opt.param_groups[0]["lr"]
check("Phi_M starts at LR/10", abs(r_init - 0.1) < 1e-9, f"ratio = {r_init:.3f}")
for _ in range(3):
    e0.train_micro_batch(make_batch(1, 64, 64), accum=1)
r_after = e0.opt.param_groups[1]["lr"] / e0.opt.param_groups[0]["lr"]
check("the ratio SURVIVES _set_lr (the bug: it was overwritten on step 1)",
      abs(r_after - 0.1) < 1e-9,
      f"after {e0.step} steps: backbone {e0.opt.param_groups[0]['lr']:.3e}, "
      f"grounding {e0.opt.param_groups[1]['lr']:.3e}, ratio {r_after:.3f}")

# and it must NOT be applied where the spec does not ask for it
e1 = Engine(DGRNet(use_checkpoint=False), DGRLoss(),
            EngineConfig(lr=1e-4, amp=False, use_checkpoint=False), "cpu")
check("default grounding_lr_scale is 1.0 (Stage 0 / Stage 2 are unscaled)",
      abs(e1.opt.param_groups[1]["lr"] / e1.opt.param_groups[0]["lr"] - 1.0) < 1e-9)

# use_checkpoint=None must leave the model's own setting alone
m_yaml = DGRNet(use_checkpoint=True)
Engine(m_yaml, DGRLoss(), EngineConfig(amp=False), "cpu")
check("EngineConfig(use_checkpoint=None) respects the model's YAML setting",
      m_yaml.use_checkpoint is True)
m_yaml2 = DGRNet(use_checkpoint=True)
Engine(m_yaml2, DGRLoss(), EngineConfig(amp=False, use_checkpoint=False), "cpu")
check("an explicit EngineConfig.use_checkpoint still overrides",
      m_yaml2.use_checkpoint is False)

# ---------------- V7: single-batch overfit -------------------------------
print("\n--- V7: single-batch overfit (fp32 FORCED, AMP disabled) ---")
print("      AMP is forced off so a precision artefact can never be mistaken")
print("      for a structural flaw; AMP stability is tested at B1 on the GPU.")
set_seed(0)
model = DGRNet(use_checkpoint=False)
crit = DGRLoss(w_ssim=0.0, w_fft=0.0, w_log=0.0, w_aux=0.0, w_mask=0.0)  # pure fidelity
cfg = EngineConfig(lr=1e-3, amp=False, use_checkpoint=False, grad_clip=1.0,
                   total_steps=400, ema_decay=0.0)
eng = Engine(model, crit, cfg, "cpu")
batch = make_batch(1, 64, 64, seed=5)

first = None
for i in range(200):
    terms, _ = eng.train_micro_batch(batch, accum=1)
    if i == 0:
        first = terms["total"]
    if i % 40 == 0 or i == 199:
        with torch.no_grad():
            model.eval()
            p = psnr(model(batch["x_tilde"])["out"], batch["b0"])
            model.train()
        print(f"      step {i:3d}  loss={terms['total']:.6f}  PSNR={p:.2f} dB")

model.eval()
with torch.no_grad():
    final_psnr = psnr(model(batch["x_tilde"])["out"], batch["b0"])
check("loss decreased substantially", terms["total"] < first * 0.2,
      f"{first:.5f} -> {terms['total']:.5f}")
check("PSNR > 40 dB on the memorised batch", final_psnr > 40.0, f"{final_psnr:.2f} dB")

print(f"\n=== V7/V8/V9 {'PASSED' if not fails else 'FAILED: ' + str(fails)} ===")
sys.exit(1 if fails else 0)
