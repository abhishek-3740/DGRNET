"""V12 (sort determinism) + V14 (bin divisibility) + DHSA structural checks. Plan A5."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from dgrnet.models.blocks.htb import DHSA, DGFF, HistogramTransformerBlock
from dgrnet.data.transforms import pad_to_multiple

torch.manual_seed(0)
fails = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


print("\n=== A5 / V12 / V14: Histogram Transformer Block ===")

# ---------------- shapes -------------------------------------------------
print("\n--- shapes ---")
for dim, heads in [(36, 1), (72, 2), (144, 4), (288, 8)]:
    blk = HistogramTransformerBlock(dim, heads)
    x = torch.rand(2, dim, 32, 32)
    y = blk(x)
    check(f"HTB dim={dim} heads={heads} preserves shape", y.shape == x.shape,
          f"{tuple(x.shape)} -> {tuple(y.shape)}")
    check(f"HTB dim={dim} finite", torch.isfinite(y).all().item())

# ---------------- V14: bin divisibility is structural --------------------
print("\n--- V14: bin divisibility after pad_to_multiple(32) ---")
sizes = [(64, 64), (129, 193), (720, 480), (33, 31), (200, 100)]
# V17 removed the free `bins` hyperparameter -- upstream Histoformer has no such
# knob, the bin factor IS num_heads.  The requirement is therefore
# HW % num_heads == 0 at every level, for every head count the model uses.
HEADS = (1, 2, 4, 8)
for f in HEADS:
    all_ok = True
    for (h, w) in sizes:
        p, _ = pad_to_multiple(torch.rand(1, 3, h, w), 32)
        ph, pw = p.shape[-2:]
        for lv in range(4):                     # L1, L2, L3, latent
            all_ok &= (((ph >> lv) * (pw >> lv)) % f == 0)
    check(f"factor={f}: HW % factor == 0 at all 4 levels for all test sizes", all_ok)

# Pad-to-32 is load-bearing for the ATTENTION, not merely for the three
# downsamples.  Measured here rather than asserted from memory: at pad=8 the
# latent level lands on odd extents (e.g. 129x193 -> 136x200 -> 17x25 at level 3,
# HW=425) and every head count above 1 fails.
broken = []
for f in HEADS:
    for (h, w) in sizes:
        p, _ = pad_to_multiple(torch.rand(1, 3, h, w), 8)
        ph, pw = p.shape[-2:]
        for lv in range(4):
            if ((ph >> lv) * (pw >> lv)) % f:
                broken.append(f)
                break
        if f in broken:
            break
check("pad=8 breaks HW % factor for every head count above 1",
      sorted(set(broken)) == [2, 4, 8], f"factors that break at pad=8: "
                                        f"{sorted(set(broken))}")

# the assertion fires rather than corrupting silently
try:
    DHSA(36, 4)(torch.rand(1, 36, 5, 5))             # 25 % 4 != 0
    check("indivisible HW raises", False)
except AssertionError as e:
    check("indivisible HW raises a clear AssertionError", "not divisible" in str(e))

try:
    DHSA(36, 5)                                      # 36 % 5 != 0
    check("dim not divisible by heads rejected", False)
except AssertionError:
    check("dim not divisible by heads rejected at construction", True)

# ---------------- sort -> unsort round trip ------------------------------
print("\n--- sort/unsort inverse (step 5 is easy to omit; nothing errors if it is) ---")
b, c, hw = 2, 36, 1024
v = torch.rand(b, c, hw)
sv, idx = torch.sort(v, dim=-1, stable=True)
restored = torch.empty_like(sv)
restored.scatter_(-1, idx, sv)
check("scatter_(idx) exactly inverts gather/sort", torch.allclose(restored, v, atol=0),
      f"max err = {float((restored - v).abs().max()):.2e}")
q = torch.rand(b, c, hw)
gathered = torch.gather(q, -1, idx)
back = torch.empty_like(q); back.scatter_(-1, idx, gathered)
check("gather then scatter round-trips Q/K too", torch.allclose(back, q, atol=0))

# ---------------- V12: sort determinism ----------------------------------
print("\n--- V12: sort determinism (stable=True, fp32) ---")
attn = DHSA(36, 1).eval()
x = torch.rand(1, 36, 32, 32)


def perm_of(t, dtype):
    with torch.no_grad():
        return torch.sort(t.to(dtype).reshape(1, 36, -1).float(), dim=-1, stable=True).indices


base32 = perm_of(x, torch.float32)
same = all(torch.equal(base32, perm_of(x, torch.float32)) for _ in range(20))
check("fp32 permutation is bit-identical across 20 forwards", same)

with torch.no_grad():
    outs = [attn(x) for _ in range(10)]
check("DHSA output is deterministic across 10 forwards",
      all(torch.equal(outs[0], o) for o in outs))

# stable=False can differ on ties; stable=True cannot
tied = torch.zeros(1, 4, 64)
tied[..., ::2] = 1.0                         # 50 % exact ties
p_stable = [torch.sort(tied, dim=-1, stable=True).indices for _ in range(5)]
check("stable=True is reproducible under heavy ties",
      all(torch.equal(p_stable[0], p) for p in p_stable))

# the measurement that motivates fp32
xf = torch.rand(1, 36, 64, 64)
u32 = xf.flatten().unique().numel()
ubf = xf.to(torch.bfloat16).flatten().unique().numel()
print(f"      fp32 unique = {u32:,}/{xf.numel():,}   bf16 unique = {ubf:,}/{xf.numel():,}"
      f"  ({100 * (1 - ubf / xf.numel()):.1f}% tied in bf16)")
check("bf16 collapses the feature map (why the sort must stay fp32)",
      ubf < u32 / 50, f"{ubf} vs {u32}")

# ---------------- fp32 enforcement under autocast ------------------------
print("\n--- (iii) sort stays fp32 under autocast ---")
with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
    y = attn(torch.rand(1, 36, 32, 32))
check("DHSA runs under bf16 autocast without error", torch.isfinite(y).all().item())
sv, _ = DHSA._stable_sort_fp32(torch.rand(1, 8, 64).to(torch.bfloat16), -1)
check("_stable_sort_fp32 returns fp32 regardless of input dtype", sv.dtype == torch.float32,
      f"dtype = {sv.dtype}")

# ---------------- DGFF ---------------------------------------------------
print("\n--- DGFF ---")
for dim in (36, 72, 144, 288):
    g = DGFF(dim)
    y = g(torch.rand(2, dim, 32, 32))
    check(f"DGFF dim={dim} shape + finite",
          y.shape == (2, dim, 32, 32) and torch.isfinite(y).all().item(),
          f"hidden = {g.h}, per-branch = {g.h // 8}")
    exp = 1.5 * g.h * dim
    act = sum(p.numel() for p in g.parameters())
    check(f"DGFF dim={dim} params ~= 1.5*h*dim", abs(act - exp) / exp < 0.15,
          f"{act:,} vs {exp:,.0f} predicted")

# ---------------- gradients ---------------------------------------------
print("\n--- gradient flow through the sort ---")
blk = HistogramTransformerBlock(36, 1)
x = torch.rand(2, 36, 32, 32, requires_grad=True)
blk(x).mean().backward()
check("input grad non-zero + finite",
      x.grad.abs().sum() > 0 and torch.isfinite(x.grad).all().item())
dead = [n for n, p in blk.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
check("every HTB parameter receives gradient", not dead, f"dead: {dead}")

print(f"\n=== A5/V12/V14 {'PASSED' if not fails else 'FAILED: ' + str(fails)} ===")
sys.exit(1 if fails else 0)
