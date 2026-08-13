"""V11 -- scene fusion: background recovered, moving object not ghosted, no seams."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from dgrnet.infer.stage3_scene import scene_pseudo_gt, fuse_scene, stage3
from dgrnet.models.dgrnet import DGRNet

torch.manual_seed(0)
fails = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


def psnr(a, b):
    mse = torch.mean((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).clamp_min(1e-12)
    return float(10 * torch.log10(1.0 / mse))


print("\n=== V11: scene-level fusion ===")

# ---- a synthetic stationary-camera scene -------------------------------
# static structured background + ONE moving object + per-frame raindrops.
N, H, W = 7, 64, 64
bg = torch.zeros(3, H, W)
bg[0] = torch.linspace(0.2, 0.8, W).view(1, W).expand(H, W)
bg[1] = 0.5
bg[2] = torch.linspace(0.8, 0.2, H).view(H, 1).expand(H, W)
bg[:, 20:40, 20:40] = 0.9                                  # a hard-edged structure

frames, clean_frames = [], []
for i in range(N):
    f = bg.clone()
    # moving object: an 8px block sweeping left -> right
    x0 = 4 + i * 7
    f[:, 48:56, x0:x0 + 8] = 0.1
    clean_frames.append(f.clone())
    # raindrops: different positions every frame (this is what median cancels)
    g = torch.Generator().manual_seed(100 + i)
    for _ in range(6):
        cy = int(torch.randint(0, H - 6, (1,), generator=g))
        cx = int(torch.randint(0, W - 6, (1,), generator=g))
        f[:, cy:cy + 6, cx:cx + 6] = torch.rand(3, 1, 1, generator=g)
    frames.append(f)

preds = torch.stack(frames)               # stand in for per-frame model outputs
clean = torch.stack(clean_frames)

med, w = scene_pseudo_gt(preds, tau_v=0.01)
print(f"      confidence W: mean {float(w.mean()):.3f}  min {float(w.min()):.3f}  "
      f"max {float(w.max()):.3f}")

# ---- background is recovered -------------------------------------------
static = torch.ones(1, H, W, dtype=torch.bool)
static[:, 48:56, :] = False                # exclude the moving-object band
p_single = psnr(frames[N // 2][:, static[0]], bg[:, static[0]])
p_median = psnr(med[:, static[0]], bg[:, static[0]])
print(f"      static background PSNR: single frame {p_single:.2f} dB -> median {p_median:.2f} dB")
check("median fusion improves the static background", p_median > p_single + 3.0,
      f"+{p_median - p_single:.2f} dB")

# ---- moving object is NOT ghosted --------------------------------------
band = slice(48, 56)
ghost_median = float((med[:, band] - clean[N // 2][:, band]).abs().mean())
fused, _, _ = fuse_scene(preds, tau_v=0.01)
ghost_fused = float((fused[N // 2][:, band] - clean[N // 2][:, band]).abs().mean())
print(f"      moving-object band error: raw median {ghost_median:.4f} -> "
      f"confidence-blended {ghost_fused:.4f}")
check("confidence guard reduces ghosting on the moving object",
      ghost_fused < ghost_median, f"{ghost_median:.4f} -> {ghost_fused:.4f}")
check("confidence is LOW where the object moves",
      float(w[:, band].mean()) < float(w[:, static[0].unsqueeze(0)[0]].mean()),
      f"moving {float(w[:, band].mean()):.3f} vs static {float(w[:, 0:40].mean()):.3f}")

# ---- blend map is smooth (no hard seams) --------------------------------
dx = (w[:, :, 1:] - w[:, :, :-1]).abs()
dy = (w[:, 1:, :] - w[:, :-1, :]).abs()
max_jump = max(float(dx.max()), float(dy.max()))
print(f"      max adjacent-pixel jump in W = {max_jump:.4f}")
check("blend map has no hard seams (max jump < 0.25)", max_jump < 0.25, f"{max_jump:.4f}")

# a HARD switch would produce jumps of ~1.0 -- confirm the test can see it
hard = (w > w.mean()).float()
hj = max(float((hard[:, :, 1:] - hard[:, :, :-1]).abs().max()),
         float((hard[:, 1:, :] - hard[:, :-1, :]).abs().max()))
check("a hard threshold WOULD be caught by this test", hj > 0.9, f"hard-switch jump = {hj:.2f}")

# ---- degenerate scenes --------------------------------------------------
print("\n--- degenerate scenes ---")
one = preds[:1]
m1, w1 = scene_pseudo_gt(one)
check("scene of 1 frame falls through without crashing",
      torch.equal(m1, one[0]) and float(w1.mean()) == 0.0)
f1, _, _ = fuse_scene(one)
check("fuse_scene on 1 frame returns that frame", torch.allclose(f1[0], one[0]))

# ---- end-to-end through the real model ----------------------------------
print("\n--- stage3 end-to-end (real model, adapt_steps=2 for speed) ---")
model = DGRNet(use_checkpoint=False).eval()
scenes = {"s0": torch.rand(3, 3, 64, 64), "s1": torch.rand(1, 3, 64, 64)}
res = stage3(model, scenes, tta=False, scales=(1.0,), adapt_steps=2, verbose=True)
check("stage3 returns one entry per scene", set(res) == {"s0", "s1"})
check("stage3 shapes preserved",
      res["s0"].shape == (3, 3, 64, 64) and res["s1"].shape == (1, 3, 64, 64))
check("stage3 output finite", all(torch.isfinite(v).all().item() for v in res.values()))

print(f"\n=== V11 {'PASSED' if not fails else 'FAILED: ' + str(fails)} ===")
sys.exit(1 if fails else 0)
