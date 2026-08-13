"""Peak-VRAM profiler per curriculum phase.  Plan step B1 (GPU only).

The Stage-1 curriculum was revised DOWN from an earlier 384px/batch-4 plan on
documented evidence -- IIRLab trained Histoformer at 128px batch 6 on ONE RTX
3090, and NCHU-CVLab reached 288px only at micro-batch 1 across 4 GPUs.  This
tool replaces that inference with a measurement on the actual card before any
long run starts.

    python -m dgrnet.tools.profile_mem --device cuda

Run this FIRST on new hardware.  If a phase OOMs, lower micro_batch and raise
accum to keep the effective batch constant -- do not lower the patch size, since
large patches matter more than large batches for restoration.
"""
from __future__ import annotations

import argparse
import gc
import threading

import torch

from ..losses.composite import DGRLoss
from ..models.dgrnet import DGRNet
from ..train.engine import STAGE1_CURRICULUM, STAGE2_CURRICULUM


class _CPUPeak:
    """Peak process RSS while a block runs, sampled on a background thread.

    The CUDA path can ask the caching allocator for an exact figure after the
    fact; there is no such counter for host memory, so the only honest CPU
    equivalent is to watch RSS while the work happens.  Reported as a FALLBACK,
    never as a substitute: RSS includes the interpreter, the loaded libraries and
    allocator slack, so it is useful for "does phase 1c blow up relative to 1a"
    and meaningless as an absolute VRAM prediction.
    """

    def __init__(self, interval: float = 0.01):
        import psutil
        self.proc = psutil.Process()
        self.interval, self.peak, self._stop = interval, 0.0, threading.Event()

    def __enter__(self):
        gc.collect()
        self.base = self.proc.memory_info().rss
        self.peak = self.base

        def watch():
            while not self._stop.wait(self.interval):
                self.peak = max(self.peak, self.proc.memory_info().rss)

        self.t = threading.Thread(target=watch, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.t.join(timeout=1.0)
        self.delta_gb = max(0.0, (self.peak - self.base)) / 2 ** 30
        return False


def probe(patch: int, micro_batch: int, use_checkpoint: bool, device: str,
          amp: bool = True) -> dict:
    cuda = device.startswith("cuda")
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = DGRNet(use_checkpoint=use_checkpoint).to(device).train()
    crit = DGRLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    b = {"x_tilde": torch.rand(micro_batch, 3, patch, patch, device=device),
         "b0": torch.rand(micro_batch, 3, patch, patch, device=device),
         "x0": torch.rand(micro_batch, 3, patch, patch, device=device),
         "mask": torch.rand(micro_batch, 1, patch, patch, device=device)}

    ok, err = True, ""

    def _steps():
        for _ in range(2):                      # 2 steps: allocator reaches steady state
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16,
                                enabled=amp and cuda):
                loss, _ = crit(model(b["x_tilde"]), b, 0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    cpu_peak = 0.0
    try:
        if cuda:
            _steps()
        else:
            with _CPUPeak() as m:               # host-RSS fallback
                _steps()
            cpu_peak = m.delta_gb
    except torch.cuda.OutOfMemoryError:         # noqa
        ok, err = False, "OOM"
    except RuntimeError as e:
        ok, err = False, str(e)[:60]
    except MemoryError:
        ok, err = False, "host OOM"

    peak = (torch.cuda.max_memory_allocated() / 2 ** 30) if cuda else cpu_peak
    del model, crit, opt, b
    if cuda:
        torch.cuda.empty_cache()
    return {"ok": ok, "peak_gb": peak, "err": err, "measure": "cuda" if cuda else "rss"}


def main(device: str, phases=None, dry_run: bool = False):
    cuda = device.startswith("cuda")
    if not cuda:
        print("\n  !! CPU FALLBACK: reporting peak process RSS, not VRAM.  This")
        print("     verifies the SCRIPT, and the relative ordering of phases; it")
        print("     does not predict GPU memory.  Re-run on the real card at B1.")
    print(f"\n=== peak {'VRAM' if cuda else 'host RSS'} per curriculum phase  ({device}) ===")
    if cuda:
        p = torch.cuda.get_device_properties(0)
        print(f"    {p.name}, {p.total_memory / 2 ** 30:.1f} GB\n")

    rows = phases or ([("stage1", ph) for ph in STAGE1_CURRICULUM]
                      + [("stage2", ph) for ph in STAGE2_CURRICULUM])
    ckpt_modes = (True,) if dry_run else (True, False)
    print(f"  {'stage':7s} {'patch':>5s} {'micro':>5s} {'ckpt':>5s} "
          f"{'peak GB':>9s}  {'src':>4s}  status")
    out = []
    for tag, ph in rows:
        for ck in ckpt_modes:
            r = probe(ph.patch, ph.micro_batch, ck, device)
            status = "ok" if r["ok"] else f"FAIL {r['err']}"
            print(f"  {tag:7s} {ph.patch:5d} {ph.micro_batch:5d} {str(ck):>5s} "
                  f"{r['peak_gb']:9.3f}  {r['measure']:>4s}  {status}")
            out.append({"stage": tag, "patch": ph.patch, "ckpt": ck, **r})
    print("\n  If a phase fails: lower micro_batch and raise accum to hold the")
    print("  effective batch constant.  Do NOT lower the patch size.")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(ap.parse_args().device)
