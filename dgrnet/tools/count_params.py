"""Parameter budget report.  Plan step A13 / spec §8 check 10.

Re-run after ANY structural change.  Earlier drafts of the spec claimed 10.5 M
with Phi_M at 0.47 M and SFT at 0.05 M; measurement showed Phi_M is 3x smaller
and SFT as originally formulated was 50x LARGER (2.48 M, because a 3x3 conv from
C to 2C is 18*C^2 params, not 2*C^2).  The totals happened to be close while
three of five line items were wrong -- which is exactly why this file exists.

    python -m dgrnet.tools.count_params
"""
from __future__ import annotations
import argparse, torch
from ..models.dgrnet import DGRNet

# A CEILING, not a figure to hit.  Set to sit near IIRLab's "11.69 M stock
# Histoformer" -- which V17 measured directly from the upstream clone as
# Histoformer at dim=30 with FULL-width DGFF (11.786 M).  Its own default
# dim=48 config is 29.868 M, so the 11.69 M in the spec was never the stock
# configuration.  Our 10.133 M is a different allocation: width 36, half-width
# DGFF, plus Phi_M / SFT / gate.  Under budget is the good direction.
TARGET = 11.29e6

def report(model=None, target: float = TARGET) -> dict:
    model = model or DGRNet()
    rep = model.param_report()
    print("\n=== DGRNet parameter budget ===")
    for k, v in rep.items():
        if k != "TOTAL":
            print(f"  {k:22s} {v:>12,}  ({v/1e6:7.3f} M)")
    print(f"  {'-'*22} {'-'*12}")
    t = rep["TOTAL"]
    print(f"  {'TOTAL':22s} {t:>12,}  ({t/1e6:7.3f} M)")
    print(f"  {'ceiling':22s} {int(target):>12,}  ({target/1e6:7.3f} M)   "
          f"headroom {100*(target-t)/target:+.1f}%")
    print(f"\n  vs the 26.1 M Restormer it replaces: {26.1e6/t:.2f}x smaller")
    print(f"  vs the 161.9 M NTIRE 2026 pipeline:  {161.9e6/t:.1f}x smaller")
    return rep

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", default="both", choices=["enc","dec","both","none"])
    a = ap.parse_args()
    report(DGRNet(sft_placement=a.sft))
