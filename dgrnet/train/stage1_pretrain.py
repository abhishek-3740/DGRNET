"""
Stage 0 / 1 / 2 training entry points.  Plan step A9, spec §3.

    Stage 0  10k it.  grounding warm-up      gate: mask IoU >= 0.55
    Stage 1 200k it.  curriculum 128/192/256 gate: >= 26.5 dB EMA, no TTA
    Stage 2 100k it.  384px, cosine restarts gate: >= 27.3 dB, LPIPS <= 0.30

All three are Phase B (GPU).  They are written and importable now so that
nothing is left to author under time pressure once hardware arrives, and so the
config surface is testable on CPU.
"""
from __future__ import annotations

import argparse
import os
from typing import Optional

import torch
from torch.utils.data import DataLoader

from ..data.raindrop_clarity import FixtureDataset, RaindropClarity
from ..data.transforms import collate
from ..eval.metrics import evaluate
from ..losses.composite import DGRLoss
from ..models.dgrnet import DGRNet
from .engine import (STAGE1_CURRICULUM, STAGE2_CURRICULUM, Engine, EngineConfig,
                     phase_for_step, set_seed)


def build_dataset(cfg, patch: int, train: bool = True):
    if cfg.get("use_fixtures", False):
        return FixtureDataset(n=cfg.get("fixture_n", 32), size=patch)
    return RaindropClarity(roots=cfg["roots"], patch_size=patch, train=train,
                           cache_path=cfg.get("mask_scale_cache"),
                           limit=cfg.get("limit"))       # `limit` = CPU dry-runs


def loader_for(ds, micro_batch: int, workers: int = 0):
    return DataLoader(ds, batch_size=micro_batch, shuffle=True, num_workers=workers,
                      collate_fn=collate, drop_last=True, pin_memory=False)


# --------------------------------------------------------------------------
def train_stage0(cfg, device="cuda"):
    """Grounding warm-up: train Phi_M alone on L_mask.

    Without this the SFT conditioning is worse than useless -- it would inject
    noise into every encoder level during the backbone's most fragile phase.

    `grounding_only` short-circuits the forward pass at Phi_M.  The backbone is
    frozen here and the mask does not depend on it, so the 22 HTBs and 14
    NAFBlocks that the earlier version ran on every one of the 10 k steps were
    pure wall-clock: the backward was already confined to Phi_M, the forward was
    not.  The checkpoint is still a full DGRNet state dict, so Stage 1 loads it
    unchanged.
    """
    set_seed(cfg.get("seed", 42))
    model = DGRNet(**cfg.get("model", {})).to(device)
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith("grounding"))
    model.grounding_only = True

    crit = DGRLoss(w_char=0.0, w_log=0.0, w_ssim=0.0, w_fft=0.0, w_aux=0.0, w_mask=1.0)
    eng = Engine(model, crit, EngineConfig(lr=2e-4, total_steps=cfg.get("steps", 10_000),
                                           use_checkpoint=False), device)
    dl = loader_for(build_dataset(cfg, 128), cfg.get("micro_batch", 16),
                    cfg.get("workers", 0))
    steps = cfg.get("steps", 10_000)
    it = iter(dl)
    while eng.step < steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl); batch = next(it)
        terms, stepped = eng.train_micro_batch(batch, accum=1)
        if stepped and eng.step % 100 == 0:
            print(f"[stage0] {eng.step}/{steps} mask={terms.get('mask', 0):.4f}")
    model.grounding_only = False          # the saved model is a full DGRNet
    torch.save(eng.state_dict(), os.path.join(cfg.get("out", "."), "stage0.pth"))
    return eng


# --------------------------------------------------------------------------
def _train_curriculum(cfg, curriculum, device, tag, ckpt_in=None, engine_cfg=None):
    set_seed(cfg.get("seed", 42))
    model = DGRNet(**cfg.get("model", {}))
    crit = DGRLoss(**cfg.get("loss", {}))
    ecfg = engine_cfg or EngineConfig(total_steps=curriculum[-1].until_step)
    eng = Engine(model, crit, ecfg, device)

    if ckpt_in and os.path.exists(ckpt_in):
        sd = torch.load(ckpt_in, map_location=device)
        model.load_state_dict(sd["ema"]["shadow"] if cfg.get("init_from_ema", True)
                              else sd["model"])
        print(f"[{tag}] initialised from {ckpt_in}")
    # Phi_M's 10x lower LR (spec §3 Stage 0) is a property of the OPTIMIZER, set
    # up in Engine._param_groups from cfg.grounding_lr_scale and re-applied by
    # _set_lr on every step.  The previous version assigned g["lr"] once here and
    # let the scheduler overwrite it on the next step -- and the line after it,
    # `eng.opt.add_param_group`, was an attribute reference, not a call, so it
    # did nothing at all.
    for g in eng.opt.param_groups:
        print(f"[{tag}] param group '{g.get('name', '?')}': "
              f"{sum(p.numel() for p in g['params']):,} params, "
              f"lr x{g.get('lr_scale', 1.0)}")

    total = curriculum[-1].until_step
    ph = phase_for_step(0, curriculum)
    dl = loader_for(build_dataset(cfg, ph.patch), ph.micro_batch, cfg.get("workers", 0))
    it = iter(dl)
    while eng.step < total:
        new_ph = phase_for_step(eng.step, curriculum)
        if new_ph is not ph:
            ph = new_ph
            print(f"[{tag}] curriculum -> patch {ph.patch}, micro {ph.micro_batch}, "
                  f"accum {ph.accum} (effective {ph.effective_batch})")
            dl = loader_for(build_dataset(cfg, ph.patch), ph.micro_batch, cfg.get("workers", 0))
            it = iter(dl)
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl); batch = next(it)
        terms, stepped = eng.train_micro_batch(batch, accum=ph.accum)
        if stepped and eng.step % ecfg.log_every == 0:
            msg = "  ".join(f"{k}={v:.4f}" for k, v in terms.items()
                            if k in ("total", "char", "log", "ssim", "fft", "aux", "mask"))
            print(f"[{tag}] {eng.step}/{total} lr={eng.lr_at(eng.step):.2e}  {msg}")
        if stepped and eng.step % cfg.get("ckpt_every", 5000) == 0:
            torch.save(eng.state_dict(), os.path.join(cfg.get("out", "."), f"{tag}_latest.pth"))
    torch.save(eng.state_dict(), os.path.join(cfg.get("out", "."), f"{tag}_final.pth"))
    return eng


def _ckpt_flag(cfg, default: bool = True) -> bool:
    """`use_checkpoint` comes from the YAML model block, not from a hard-coded
    engine default that silently overrode it."""
    return bool(cfg.get("model", {}).get("use_checkpoint", default))


def train_stage1(cfg, device="cuda"):
    return _train_curriculum(
        cfg, STAGE1_CURRICULUM, device, "stage1",
        ckpt_in=cfg.get("stage0_ckpt"),
        # grounding_lr_scale=0.1: Phi_M enters joint training at LR/10 so the
        # warm-started mask is refined, not overwritten (spec §3 Stage 0).
        engine_cfg=EngineConfig(lr=3e-4, total_steps=200_000,
                                use_checkpoint=_ckpt_flag(cfg),
                                grounding_lr_scale=0.1))


def train_stage2(cfg, device="cuda"):
    return _train_curriculum(
        cfg, STAGE2_CURRICULUM, device, "stage2",
        ckpt_in=cfg.get("stage1_ckpt"),
        # Stage 2 is fully joint: by now Phi_M has trained alongside the backbone
        # for 200 k steps and has no privileged status left to protect.
        engine_cfg=EngineConfig(lr=1e-4, total_steps=100_000, restart_period=25_000,
                                use_checkpoint=_ckpt_flag(cfg)))


# --------------------------------------------------------------------------
if __name__ == "__main__":
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["0", "1", "2"], required=True)
    ap.add_argument("--config", default="dgrnet/configs/dgrnet_base.yaml")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)
    os.makedirs(cfg.get("out", "."), exist_ok=True)
    {"0": train_stage0, "1": train_stage1, "2": train_stage2}[a.stage](cfg, a.device)
