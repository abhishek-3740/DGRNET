"""Re-evaluate Gate 0 (mask IoU) on any Stage-0 checkpoint, at any time.

Stage 0 gates itself on the way out, but that reading is gone once the process
exits.  This re-runs it against a checkpoint on disk, so the number can be
reproduced, compared across runs, or checked after changing the val split.

    python -m dgrnet.tools.eval_gate0 --config dgrnet/configs/dgrnet_laptop_day.yaml
    python -m dgrnet.tools.eval_gate0 --config <cfg> --weights runs/x/stage0_FAILED_GATE.pth
    python -m dgrnet.tools.eval_gate0 --config <cfg> --sweep

Exit code is 0 on pass and 1 on fail, so it can gate a shell pipeline.

WHICH WEIGHTS.  Defaults to the EMA shadow, because that is what Stage 1 loads
(`init_from_ema: true`).  `--live` reads the raw weights instead; expect the EMA
copy to score higher, and expect the gap to be largest early in training.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import yaml

from ..models.dgrnet import DGRNet
from ..train.engine import validate_mask
from ..train.stage1_pretrain import build_val_loader


def load_into(model: DGRNet, path: str, live: bool = False) -> str:
    """Accepts an Engine checkpoint or a bare state_dict.  Returns what it used."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd and "ema" in sd:
        if live:
            model.load_state_dict(sd["model"])
            return f"live weights @ step {sd.get('step', '?')}"
        model.load_state_dict(sd["ema"]["shadow"])
        return f"EMA shadow @ step {sd.get('step', '?')}"
    model.load_state_dict(sd.get("state_dict", sd))
    return "bare state_dict"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="dgrnet/configs/dgrnet_base.yaml")
    ap.add_argument("--weights", default=None,
                    help="default: <out>/stage0.pth, falling back to "
                         "<out>/stage0_FAILED_GATE.pth")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threshold", type=float, default=None,
                    help="pass mark (default: cfg.gate0_threshold or 0.55)")
    ap.add_argument("--mask-threshold", type=float, default=0.5,
                    help="value at which the soft masks are binarised")
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--live", action="store_true", help="score the raw weights, not the EMA copy")
    ap.add_argument("--sweep", action="store_true",
                    help="also report IoU across binarisation thresholds -- a mask "
                         "that only fails at 0.5 is calibrated wrong, not untrained")
    a = ap.parse_args()

    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)

    out = cfg.get("out", ".")
    weights = a.weights
    if weights is None:
        for cand in ("stage0.pth", "stage0_FAILED_GATE.pth"):
            if os.path.exists(os.path.join(out, cand)):
                weights = os.path.join(out, cand)
                break
    if weights is None or not os.path.exists(weights):
        print(f"ERROR: no Stage-0 checkpoint found. Looked in {out}/ for "
              f"stage0.pth and stage0_FAILED_GATE.pth. Pass --weights explicitly.")
        return 1

    gate = a.threshold if a.threshold is not None else float(cfg.get("gate0_threshold", 0.55))

    model = DGRNet(**cfg.get("model", {}))
    which = load_into(model, weights, a.live)
    model.to(a.device)

    val_dl = build_val_loader(cfg, 0)
    if val_dl is None:
        print("ERROR: no validation split -- check `roots`/`val_frac` in the config.")
        return 1

    print(f"\n=== Gate 0: mask IoU ===")
    print(f"  checkpoint : {weights}")
    print(f"  weights    : {which}")
    print(f"  val split  : {len(val_dl.dataset)} frames from held-out scenes")

    m = validate_mask(model, val_dl, a.device, threshold=a.mask_threshold,
                      max_batches=a.max_batches)
    passed = m["iou"] >= gate
    print(f"\n  aggregate IoU  : {m['iou']:.4f}    (gate: >= {gate})")
    print(f"  per-image mean : {m['iou_per_image']:.4f}")
    print(f"  worst frame    : {m['iou_min']:.4f}")
    print(f"  frames scored  : {m['n']}  ({m['empty']} with no drops in either)")
    print(f"\n  RESULT: {'PASS' if passed else 'FAIL'}")

    if a.sweep:
        print("\n  IoU vs binarisation threshold:")
        best_t, best_v = a.mask_threshold, m["iou"]
        for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            s = validate_mask(model, val_dl, a.device, threshold=t,
                              max_batches=a.max_batches)
            mark = "  <-- gate" if abs(t - a.mask_threshold) < 1e-9 else ""
            print(f"    {t:.1f}: {s['iou']:.4f}{mark}")
            if s["iou"] > best_v:
                best_t, best_v = t, s["iou"]
        if best_t != a.mask_threshold and best_v >= gate > m["iou"]:
            print(f"\n  NOTE: it would pass at threshold {best_t:.1f} ({best_v:.4f}).")
            print(f"  That means Phi_M HAS learned the drops but its output is "
                  f"mis-calibrated,\n  which is a different problem from an untrained "
                  f"mask -- and a much easier one.\n  Do not just move the gate: the "
                  f"0.5 binarisation is what the SFT path assumes.")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
