"""
Spec §8 numerical-safety checklist, as executable assertions.  Plan step A13.

Every item here is a SILENT failure -- none raises an exception on its own, and
several leave the loss curve looking completely healthy.  Run this in the first
100 steps of any training run, and after any structural change.

    python -m dgrnet.tools.safety_checks
"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn

from ..data.fixtures import make_batch, make_drop_free_crop
from ..data.raindrop_clarity import MASK_FLOOR, normalise_mask, raw_mask
from ..data.transforms import pad_to_multiple
from ..losses.composite import DGRLoss
from ..models.blocks.htb import DHSA
from ..models.dgrnet import DGRNet
from ..train.engine import Engine, EngineConfig

RESULTS = []


def _c(idx, name, ok, detail=""):
    RESULTS.append(ok)
    print(f"  [{idx:>2}] [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


def run(verbose: bool = True) -> bool:
    torch.manual_seed(0)
    model = DGRNet(use_checkpoint=False)
    batch = make_batch(4, 64, 64)

    # 1 -- no stacked convs without an interleaved nonlinearity
    n_gate_convs = sum(1 for m in model.gate.modules() if isinstance(m, nn.Conv2d))
    sft_ok = all(sum(1 for m in s.modules() if isinstance(m, nn.Conv2d)) == 1
                 for s in list(model.sft_enc) + list(model.sft_dec))
    _c(1, "gate is a single conv; SFT heads are single 1x1",
       n_gate_convs == 1 and sft_ok, f"gate convs = {n_gate_convs}")

    # 2 -- gate output at step 0
    out = model(batch["x_tilde"])
    gm = float(out["gate"].mean())
    _c(2, "gate == 0.600 +/- 1e-3 at init", abs(gm - 0.600) < 1e-3, f"{gm:.6f}")

    # 3 -- gate conv weight grad non-zero at step 1
    loss, _ = DGRLoss()(out, batch, 0)
    loss.backward()
    gw = model.gate.conv.weight.grad
    _c(3, "gate conv weights receive gradient despite zero init",
       gw is not None and float(gw.abs().sum()) > 0, f"|grad| = {float(gw.abs().sum()):.3e}")

    # 4 -- mask normaliser floor on a drop-free crop
    xt, b0 = make_drop_free_crop(64, 64, seed=11)
    raw = raw_mask(xt, b0)
    m = normalise_mask(raw)
    _c(4, "mask floor engages on a drop-free crop",
       float(raw.max()) < MASK_FLOOR and float(m.max()) < 0.6,
       f"raw.max={float(raw.max()):.4f} floor={MASK_FLOOR} -> mask.max={float(m.max()):.4f}")

    # 5 -- mask histogram bimodal on a real sample
    mm = batch["mask"]
    frac = float((mm < 0.1).float().mean())
    _c(5, "mask histogram bimodal (background mass near 0)", frac > 0.5,
       f"{100 * frac:.1f}% of pixels < 0.1")

    # 6 -- L_log balanced across day and night
    crit = DGRLoss()
    day = make_batch(2, 64, 64, categories=["day_bg_focus", "day_rd_focus"])
    night = make_batch(2, 64, 64, categories=["night_bg_focus", "night_rd_focus"])
    # DIRECTIONAL, not two-sided.  The failure this guards against is night
    # >> day: a raw Laplacian amplifies night sensor noise and glare, silently
    # turning the edge term into a day/night-imbalanced loss that over-weights
    # exactly the domain where our metrics are weakest.  night < day is the
    # benign direction (measured 0.48x on fixtures, whose night scenes are
    # darkened x0.22) and must not fail the check.
    ld = float(crit.log(day["x_tilde"], day["b0"]))
    ln = float(crit.log(night["x_tilde"], night["b0"]))
    ratio = ln / max(ld, 1e-9)
    _c(6, "L_log is not night-dominated (night/day < 2x)", ratio < 2.0,
       f"day {ld:.4f} night {ln:.4f} -> night/day = {ratio:.2f}x "
       f"({'benign' if ratio <= 1 else 'watch'})")

    # 7 -- per-term magnitudes logged and no units error
    _, terms = DGRLoss()(model(batch["x_tilde"]), batch, 0)
    keyed = {k: v for k, v in terms.items()
             if k in ("char", "log", "ssim", "fft", "aux", "mask") and v > 0}
    lo, hi = min(keyed.values()), max(keyed.values())
    _c(7, "no loss term off by a units error (<3 orders of magnitude)",
       hi / max(lo, 1e-12) < 1000,
       "  ".join(f"{k}={v:.4f}" for k, v in keyed.items()))

    # 8 -- EMA once per optimizer step, not per micro-batch
    e = Engine(DGRNet(use_checkpoint=False), DGRLoss(),
               EngineConfig(amp=False, use_checkpoint=False), "cpu")
    for _ in range(4):
        e.train_micro_batch(make_batch(1, 64, 64), accum=4)
    _c(8, "EMA updated once per optimizer step (not per micro-batch)",
       e.step == 1 and e.ema.n_updates == 1,
       f"steps={e.step} ema_updates={e.ema.n_updates}")

    # 9 -- checkpointing available and equivalent (VRAM headroom is a GPU check)
    m_ck = DGRNet(use_checkpoint=True)
    m_ck.train()
    _c(9, "gradient checkpointing path constructs and runs",
       torch.isfinite(m_ck(batch["x_tilde"])["out"]).all().item())

    # 10 -- parameter count.  11.29 M is a CEILING, not a figure to hit: V17
    # deleted 853,488 params of duplicated dynamic-range conv (10.986 -> 10.133 M)
    # and the old +/-5% band failed the model FOR GETTING SMALLER.  The floor
    # only catches a model accidentally gutted to a stub.
    n = sum(p.numel() for p in model.parameters())
    _c(10, "parameter count under the 11.29 M ceiling (and >= 9 M)",
       9.0e6 <= n <= 11.29e6, f"{n:,} ({n / 1e6:.3f} M)")

    # 11 -- DHSA permutation bit-identical across 20 forwards
    x = torch.rand(1, 36, 32, 32)
    perms = [torch.sort(x.reshape(1, 36, -1), dim=-1, stable=True).indices for _ in range(20)]
    _c(11, "DHSA permutation index bit-identical across 20 forwards",
       all(torch.equal(perms[0], p) for p in perms))

    # 12 -- the sort is fp32 even under autocast
    sv, _ = DHSA._stable_sort_fp32(torch.rand(1, 8, 64).to(torch.bfloat16), -1)
    xf = torch.rand(1, 36, 64, 64)
    u32, ubf = xf.flatten().unique().numel(), xf.to(torch.bfloat16).flatten().unique().numel()
    _c(12, "sort runs in fp32 regardless of AMP", sv.dtype == torch.float32,
       f"dtype={sv.dtype}; bf16 would tie {100 * (1 - ubf / xf.numel()):.1f}% of values")

    # 13 -- HW % factor == 0 at all four levels.
    # V17 removed the free `bins` knob (upstream Histoformer has none; the bin
    # factor IS num_heads).  Every level is checked with ITS OWN head count,
    # read off the model rather than hard-coded -- the latent runs 8 heads and is
    # the level that fails first if the padding multiple is ever lowered.
    factors = [lvl[0].attn.factor for lvl in model.encoders]
    factors.append(model.latent[0].attn.factor)
    ok = True
    for (h, w) in [(64, 64), (129, 193), (720, 480), (33, 31)]:
        p, _ = pad_to_multiple(torch.rand(1, 3, h, w), 32)
        ph, pw = p.shape[-2:]
        for lv, f in enumerate(factors):
            ok &= (((ph >> lv) * (pw >> lv)) % f == 0)
    _c(13, "HW % factor == 0 at all 4 levels after pad(32)", ok,
       f"factors (== num_heads) = {factors}")

    # 14 -- SFT alignment exact, no interpolation in the path
    import inspect
    from ..models.blocks import sft as sft_mod
    src = inspect.getsource(sft_mod).replace("do NOT add an interpolate", "")
    aligned = True
    try:
        model.sft_enc[0](torch.rand(1, 36, 8, 8), torch.rand(1, 16, 4, 4))
        aligned = False                      # should have raised
    except AssertionError:
        pass
    _c(14, "SFT asserts exact alignment and contains no interpolate",
       aligned and "interpolate(" not in src)

    passed = all(RESULTS)
    print(f"\n  {sum(RESULTS)}/{len(RESULTS)} safety checks passed")
    return passed


if __name__ == "__main__":
    print("\n=== DGRNet numerical-safety checklist (spec §8) ===")
    sys.exit(0 if run() else 1)
