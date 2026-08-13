"""V3 (gate init) + V13 (SFT alignment).  Plan A6."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import inspect, torch, torch.nn as nn
from dgrnet.models.blocks.sft import SFT, AdaptiveGate

fails = []
def check(n, c, d=""):
    print(f"  [{'PASS' if c else 'FAIL'}] {n}{'  ' + d if d else ''}")
    if not c: fails.append(n)

print("\n=== V3 / V13: SFT + AdaptiveGate ===")
print("\n--- V3: gate initialisation ---")
g = AdaptiveGate(36)
x_in, rest = torch.rand(2,3,32,32), torch.rand(2,3,32,32)
m, f = torch.rand(2,1,32,32), torch.rand(2,36,32,32)
out, G = g(x_in, rest, m, f)
check("G == 0.600 +/- 1e-4 at init", abs(float(G.mean().detach())-0.6) < 1e-4, f"mean={float(G.mean().detach()):.6f}")
check("G uniform at init (std < 1e-6)", float(G.std().detach()) < 1e-6, f"std={float(G.std().detach()):.2e}")
check("bias == ln(0.6/0.4) = 0.405465", abs(float(g.conv.bias[0])-0.405465) < 1e-5, f"bias={float(g.conv.bias[0]):.6f}")
print(f"      naive 'bias=0.6' gives sigmoid(0.6) = {float(torch.sigmoid(torch.tensor(0.6))):.4f}  <- the error avoided")
check("gate is ONE conv, not two", sum(1 for mm in g.modules() if isinstance(mm, nn.Conv2d)) == 1)
check("gate is 334 params", sum(p.numel() for p in g.parameters()) == 334)
check("output == 0.4*x + 0.6*T at init", torch.allclose(out, x_in*0.4 + rest*0.6, atol=1e-5))

x_in.requires_grad_(True); rest.requires_grad_(True)
out, G = g(x_in, rest, m, f)
out.mean().backward()
check("zero-init gate weights still receive gradient", float(g.conv.weight.grad.abs().sum()) > 0,
      f"|grad|={float(g.conv.weight.grad.abs().sum()):.3e}")
check("x~ path receives gradient", float(x_in.grad.abs().sum()) > 0)
check("restored path receives gradient", float(rest.grad.abs().sum()) > 0)

print("\n--- SFT ---")
s = SFT(cond_ch=64, feat_ch=288)
feat, cond = torch.rand(2,288,8,8), torch.rand(2,64,8,8)
check("SFT is identity at init (gamma=1, beta=0)", torch.allclose(s(feat, cond), feat, atol=1e-6))
check("SFT preserves shape", s(feat, cond).shape == feat.shape)
old = sum(p.numel() for p in nn.Sequential(nn.Conv2d(1,288,3,1,1), nn.LeakyReLU(0.2), nn.Conv2d(288,576,3,1,1)).parameters())
new = sum(p.numel() for p in s.parameters())
check("1x1 trunk head >20x cheaper than the 2-conv form", old/new > 20, f"{old:,} -> {new:,}  ({old/new:.0f}x)")

print("\n--- V13: alignment is an assertion, never an interpolation ---")
try:
    s(torch.rand(2,288,8,8), torch.rand(2,64,4,4)); check("mismatch raises", False)
except AssertionError as e:
    check("resolution mismatch raises a clear AssertionError", "do NOT add an interpolate" in str(e))
src = inspect.getsource(sys.modules['dgrnet.models.blocks.sft']).replace("do NOT add an interpolate", "")
check("no interpolate anywhere in the SFT module", "interpolate(" not in src)

print(f"\n=== V3/V13 {'PASSED' if not fails else 'FAILED: ' + str(fails)} ===")
sys.exit(1 if fails else 0)
