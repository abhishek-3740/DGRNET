"""Score a checkpoint on a held-out split -- the final "did it work" number.

Stage 1/2 validate on a holdout carved out of the TRAINING data, because that
number drives model selection and must be cheap enough to run every val_every
steps.  It is therefore not an unbiased estimate: `stage1_best.pth` was chosen
by maximising it.

This script exists to score the split that selection never touched:

    UAV-Rain1k       test/input + test/target   (--split test)
    Raindrop Clarity the scene-level holdout    (--split val)

    python -m dgrnet.tools.evaluate --config dgrnet/configs/dgrnet_uav_rain1k.yaml \
        --weights runs/uav_rain1k/stage1_best.pth --split test

    # with the full inference path (8-fold geometric + multi-scale median)
    python -m dgrnet.tools.evaluate --config <cfg> --weights <pth> --split test --tta

Reports PSNR(Y), SSIM(Y), LPIPS and the challenge score, plus the mask IoU so a
degraded Phi_M shows up here rather than being inferred from a bad PSNR.

REPORT TTA AND NON-TTA AS SEPARATE ROWS.  TTA is legitimate for benchmark
scoring and costs ~9x inference; conflating them flatters the cheap number.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import yaml
from torch.utils.data import DataLoader

from ..data.transforms import collate
from ..eval.metrics import LPIPSMetric, challenge_score, evaluate as eval_pair
from ..eval.metrics import mask_iou_counts
from ..infer.ensemble import predict
from ..models.dgrnet import DGRNet


def build_split(cfg, split: str, limit=None):
    """The split this script scores.  Deliberately separate from
    train/stage1_pretrain.build_val_loader: that one is tuned for cheap
    in-training validation, this one is for a final honest number."""
    if cfg.get("dataset_type", "raindrop_clarity") == "uav_rain1k":
        from ..data.uav_rain1k import UAVRain1k
        return UAVRain1k(root=cfg["data_root"], train=False, split=split,
                         cache_path=cfg.get("mask_scale_cache"),
                         seed=cfg.get("seed", 42),
                         val_frac=cfg.get("val_frac", 0.10),
                         mask_floor=cfg.get("mask_floor"), limit=limit)
    from ..data.raindrop_clarity import RaindropClarity
    if split == "test":
        print("[eval] Raindrop Clarity has no separate test/ split; "
              "scoring the scene-level holdout instead (--split val).")
        split = "val"
    roots = cfg.get("val_roots") or cfg["roots"]
    return RaindropClarity(roots=roots, train=False, split=split,
                           cache_path=cfg.get("mask_scale_cache"),
                           seed=cfg.get("seed", 42),
                           val_frac=cfg.get("val_frac", 0.05),
                           mask_floor=cfg.get("mask_floor"), limit=limit)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val", "train", "all"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--scales", default="1.0,0.8,1.2")
    ap.add_argument("--live", action="store_true", help="raw weights, not EMA")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-lpips", action="store_true")
    a = ap.parse_args()

    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)
    if not os.path.exists(a.weights):
        print(f"ERROR: no such checkpoint: {a.weights}")
        return 1

    ds = build_split(cfg, a.split, a.limit)
    if len(ds) == 0:
        print(f"ERROR: split '{a.split}' is empty -- check data paths in {a.config}")
        return 1
    dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)

    model = DGRNet(**cfg.get("model", {}))
    sd = torch.load(a.weights, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd and "ema" in sd:
        model.load_state_dict(sd["model"] if a.live else sd["ema"]["shadow"])
        src = ("live" if a.live else "EMA") + f" @ step {sd.get('step', '?')}"
    else:
        model.load_state_dict(sd.get("state_dict", sd))
        src = "bare state_dict"
    model.use_checkpoint = False
    model.eval().to(a.device)

    lp = None if a.no_lpips else LPIPSMetric(a.device)
    if lp is not None:
        try:
            z = torch.zeros(1, 3, 64, 64, device=a.device)
            lp(z, z)
        except Exception as e:                                     # noqa: BLE001
            print(f"[eval] LPIPS unavailable ({type(e).__name__}) -- reporting 0, "
                  f"which is NOT comparable to a leaderboard number.")
            lp = None

    scales = tuple(float(s) for s in a.scales.split(",")) if a.tta else (1.0,)
    print(f"  checkpoint : {a.weights}  ({src})")
    print(f"  split      : {a.split}  ({len(ds)} frames)")
    print(f"  TTA        : {'8-fold + ' + str(scales) if a.tta else 'off'}")

    acc = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0}
    inter_sum = union_sum = 0.0
    n = 0
    with torch.no_grad():
        for i, b in enumerate(dl, 1):
            x = b["x_tilde"].to(a.device)
            y = predict(model, x, tta=a.tta, scales=scales, reduce="median")
            m = eval_pair(y.float(), b["b0"].to(a.device).float(), lp)
            for k in acc:
                acc[k] += m[k]
            inter, union = mask_iou_counts(model(x)["mask"].float(),
                                           b["mask"].to(a.device).float())
            inter_sum += float(inter.sum()); union_sum += float(union.sum())
            n += 1
            if i % 25 == 0:
                print(f"    {i}/{len(ds)}  running PSNR {acc['psnr'] / i:.3f}")

    out = {k: v / n for k, v in acc.items()}
    out["score"] = challenge_score(out["psnr"], out["ssim"], out["lpips"])
    iou = 1.0 if union_sum == 0 else inter_sum / union_sum

    print(f"\n{'=' * 60}")
    print(f"  split '{a.split}' -- {n} frames -- TTA {'on' if a.tta else 'off'}")
    print(f"    PSNR(Y) : {out['psnr']:.4f}")
    print(f"    SSIM(Y) : {out['ssim']:.4f}")
    print(f"    LPIPS   : {out['lpips']:.4f}" + ("  (NOT MEASURED)" if lp is None else ""))
    print(f"    Score   : {out['score']:.4f}   = PSNR + 10*SSIM - 5*LPIPS")
    print(f"    mask IoU: {iou:.4f}")
    print(f"{'=' * 60}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
