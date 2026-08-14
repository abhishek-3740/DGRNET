"""Run a trained DGRNet over a folder of images and write the restored PNGs.

This is the only way to actually USE a trained checkpoint.  Everything else in
this repository trains or measures; nothing produced a viewable image until this
existed.

    # simplest form
    python -m dgrnet.infer.predict_cli --weights runs/day_laptop/stage1_best.pth \
        --input my_photos --output restored

    # benchmark-quality, ~9x slower (8-fold geometric TTA + 3 scales)
    python -m dgrnet.infer.predict_cli --weights ... --input ... --output ... --tta

    # look at what the mask branch sees
    python -m dgrnet.infer.predict_cli --weights ... --input ... --output ... --save-mask

Notes that matter:

* **Padding is handled internally.** The backbone needs a multiple of 32; inputs
  are reflect-padded and the output is cropped back, so any resolution works and
  the file you get out is the size of the file you put in.
* **The EMA weights are used by default**, matching how the gates are scored.
  `--live` overrides.
* **`--tta` is for scoring, not for looking.** It runs the model 8x (or 24x with
  scales) and takes a per-pixel median.  On a laptop that is minutes per image.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

from ..models.dgrnet import DGRNet
from .ensemble import predict

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def load_model(weights: str, cfg_model: dict, device: str, live: bool = False):
    """Accepts an Engine checkpoint or a bare state_dict."""
    sd = torch.load(weights, map_location="cpu", weights_only=False)
    model = DGRNet(**(cfg_model or {}))
    if isinstance(sd, dict) and "model" in sd and "ema" in sd:
        src = "live weights" if live else "EMA shadow"
        model.load_state_dict(sd["model"] if live else sd["ema"]["shadow"])
        src += f" @ step {sd.get('step', '?')}"
    else:
        model.load_state_dict(sd.get("state_dict", sd))
        src = "bare state_dict"
    model.use_checkpoint = False          # never needed without gradients
    return model.eval().to(device), src


def list_images(path: str):
    if os.path.isfile(path):
        return [path]
    out = []
    for dirpath, _, names in os.walk(path):
        for n in sorted(names):
            if os.path.splitext(n)[1].lower() in IMG_EXT:
                out.append(os.path.join(dirpath, n))
    return sorted(out)


def to_tensor(path: str) -> torch.Tensor:
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).contiguous()


def save_image(t: torch.Tensor, path: str):
    a = (t.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(a.round().astype(np.uint8)).save(path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Restore raindrop images with DGRNet.")
    ap.add_argument("--weights", required=True, help="a .pth checkpoint")
    ap.add_argument("--input", required=True, help="image file or a directory")
    ap.add_argument("--output", required=True, help="directory to write into")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--config", default=None,
                    help="YAML whose `model:` block built the checkpoint. Only "
                         "needed if it was not the default architecture.")
    ap.add_argument("--tta", action="store_true",
                    help="8-fold geometric ensemble + multi-scale (slow, better)")
    ap.add_argument("--scales", default="1.0,0.8,1.2",
                    help="comma-separated, only used with --tta")
    ap.add_argument("--live", action="store_true", help="use raw weights, not EMA")
    ap.add_argument("--save-mask", action="store_true",
                    help="also write <name>_mask.png, the predicted drop map")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ext", default=".png", help="output extension")
    a = ap.parse_args()

    cfg_model = {}
    if a.config:
        import yaml
        with open(a.config) as fh:
            cfg_model = (yaml.safe_load(fh) or {}).get("model", {})
    cfg_model = dict(cfg_model)
    cfg_model.pop("use_checkpoint", None)          # meaningless at inference

    if not os.path.exists(a.weights):
        print(f"ERROR: no such checkpoint: {a.weights}")
        return 1
    files = list_images(a.input)
    if not files:
        print(f"ERROR: no images found in {a.input}\n"
              f"  Looked for: {', '.join(IMG_EXT)}")
        return 1
    if a.limit:
        files = files[:a.limit]

    model, src = load_model(a.weights, cfg_model, a.device, a.live)
    scales = tuple(float(s) for s in a.scales.split(",")) if a.tta else (1.0,)

    print(f"  checkpoint : {a.weights}  ({src})")
    print(f"  device     : {a.device}")
    print(f"  images     : {len(files)}")
    print(f"  TTA        : {'8-fold + scales ' + str(scales) if a.tta else 'off'}")
    os.makedirs(a.output, exist_ok=True)

    t0 = time.time()
    for i, f in enumerate(files, 1):
        x = to_tensor(f).to(a.device)
        y = predict(model, x, tta=a.tta, scales=scales, reduce="median")
        stem = os.path.splitext(os.path.basename(f))[0]
        dst = os.path.join(a.output, stem + a.ext)
        save_image(y, dst)

        if a.save_mask:
            with torch.no_grad():
                m = model(x)["mask"]
            save_image(m.repeat(1, 3, 1, 1), os.path.join(a.output, stem + "_mask.png"))

        el = time.time() - t0
        print(f"  [{i}/{len(files)}] {os.path.basename(f)} "
              f"{tuple(x.shape[-2:])} -> {dst}   "
              f"({el / i:.1f}s/img, ETA {(len(files) - i) * el / i / 60:.1f} min)")

    print(f"\nDone. {len(files)} images in {time.time() - t0:.1f}s -> {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
