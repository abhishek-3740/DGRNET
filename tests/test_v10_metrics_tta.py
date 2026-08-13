"""A10 (challenge metrics) + V10 (TTA involution)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from dgrnet.eval.metrics import psnr_y, ssim_y, challenge_score
from dgrnet.infer.ensemble import geometric_tta, multi_scale, _fwd, _inv

fails = []
def check(n, c, d=""):
    print(f"  [{'PASS' if c else 'FAIL'}] {n}{'  ' + d if d else ''}")
    if not c: fails.append(n)

print("\n=== A10 / V10: metrics + ensemble ===")
print("\n--- score formula reproduces the published NTIRE leaderboard ---")
rows = [("AIIA-Lab",28.3392,0.8265,0.2732,35.2378), ("raingod",28.2817,0.8255,0.2636,35.2186),
        ("BUU_CV",28.1469,0.8222,0.2665,35.0360), ("ULR",27.0572,0.7966,0.2547,33.7505),
        ("Rain-SVNIT",25.8245,0.7638,0.3623,31.6514)]
for name, p, s, l, off in rows:
    got = challenge_score(p, s, l)
    check(f"{name:12s} {got:.4f} vs official {off:.4f}", abs(got-off) < 2e-3, f"delta {abs(got-off):.5f}")

print("\n--- metric sanity ---")
t = torch.rand(2,3,64,64)
check("PSNR(x,x) is huge", psnr_y(t,t) > 90, f"{psnr_y(t,t):.1f} dB")
check("SSIM(x,x) == 1", abs(ssim_y(t,t)-1.0) < 1e-4, f"{ssim_y(t,t):.6f}")
n = (t + 0.05*torch.randn_like(t)).clamp(0,1)
check("PSNR degrades with noise", 20 < psnr_y(n,t) < 40, f"{psnr_y(n,t):.2f} dB")
check("SSIM degrades with noise", 0.3 < ssim_y(n,t) < 0.99, f"{ssim_y(n,t):.4f}")

print("\n--- V10: TTA involution (identity model must return the input EXACTLY) ---")
x = torch.rand(2,3,64,64); ident = lambda z: z
for k in range(8):
    check(f"D4 element k={k}: inv(fwd(x)) == x", torch.equal(_inv(_fwd(x,k),k), x))
y = geometric_tta(ident, x, "median")
check("8-fold median TTA on identity returns input", torch.allclose(y,x,atol=1e-6), f"max err {float((y-x).abs().max()):.2e}")
y = geometric_tta(ident, x, "mean")
check("8-fold mean TTA on identity returns input", torch.allclose(y,x,atol=1e-6), f"max err {float((y-x).abs().max()):.2e}")
check("all 8 D4 elements are distinct", len({hash(_fwd(x,k).numpy().tobytes()) for k in range(8)}) == 8)
check("multi_scale @1.0 on identity returns input", torch.allclose(multi_scale(ident,x,(1.0,),"median",tta=True), x, atol=1e-6))
ms = multi_scale(ident, x, (1.0,0.8,1.2), "median", tta=False)
check("multi_scale 3 scales: shape + finite", ms.shape == x.shape and torch.isfinite(ms).all().item())

def bad_inv(z,k):
    if k>=4: z=z.transpose(2,3)
    if k%4>=2: z=torch.flip(z,[2])
    if k%2==1: z=torch.flip(z,[3])
    return z
check("a REVERSED inverse order would be caught by this test",
      any(not torch.equal(bad_inv(_fwd(x,k),k), x) for k in range(8)))

print(f"\n=== A10/V10 {'PASSED' if not fails else 'FAILED: ' + str(fails)} ===")
sys.exit(1 if fails else 0)
