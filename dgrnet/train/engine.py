"""
Training engine: accumulation, EMA, gradient checkpointing, curriculum, AMP.
Plan step A9, spec §3.
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn


@torch.no_grad()
def validate(model: nn.Module, loader, device, lpips_metric=None,
             max_batches: Optional[int] = None) -> Dict[str, float]:
    """Challenge-protocol validation.  Gates 1 and 2 (spec §3) are read off this.

    Returns dict(psnr, ssim, lpips, score, n) averaged PER IMAGE, using
    dgrnet.eval.metrics -- studio-swing BT.601 luma and a 'valid'-window SSIM,
    the MATLAB/basicsr convention the leaderboard is computed with.

    Two things this must get right, both of which are easy to get wrong:

    * **Pass the EMA SHADOW, not the live model.**  Both gates are specified
      "with EMA weights, no TTA".  Validating the live weights measures a
      different model than the one the gate is about, and it reads lower.
    * **batch_size must be 1.**  Averaging per-batch means over ragged batches
      silently weights the last, short batch like a full one.  With full-size
      val frames there is no reason to batch anyway, so this asserts rather
      than trying to be clever about it.

    No autocast: metrics are protocol numbers and belong in fp32.  No TTA -- the
    ensembling in dgrnet/infer/ is a Stage-3 concern and would make the Gate-1
    reading incomparable to the number the gate was set from.
    """
    from ..eval.metrics import challenge_score, evaluate

    was_training = model.training
    model.eval()
    acc = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0}
    n = 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x = batch["x_tilde"].to(device)
        assert x.shape[0] == 1, (
            f"validation loader must use batch_size=1, got {x.shape[0]} -- "
            f"see the docstring")
        pred = model(x)["out"].float()
        m = evaluate(pred, batch["b0"].to(device).float(), lpips_metric)
        for k in acc:
            acc[k] += m[k]
        n += 1
    model.train(was_training)

    out = {k: v / n for k, v in acc.items()} if n else dict(acc)
    out["score"] = challenge_score(out["psnr"], out["ssim"], out["lpips"])
    out["n"] = n
    return out


@torch.no_grad()
def validate_mask(model: nn.Module, loader, device, threshold: float = 0.5,
                  max_batches: Optional[int] = None) -> Dict[str, float]:
    """Gate 0 (spec §3): mask IoU of Phi_M on the held-out split.

    Returns dict(iou, iou_per_image, n, empty).  `iou` is the AGGREGATE
    (sum intersection / sum union) and is the number the gate is read off;
    `iou_per_image` is the mean of per-frame IoUs and is reported because a
    healthy aggregate can hide a handful of frames at ~0.

    PASS THE EMA SHADOW.  Stage 1 initialises from `sd["ema"]["shadow"]`
    (`init_from_ema: true`), so the shadow is the mask Stage 1 actually consumes.
    Gating the live weights measures a model that is then thrown away.

    Uses the model's `grounding_only` fast path when available: Phi_M does not
    depend on the backbone, so running 22 HTBs + 14 NAFBlocks per frame here buys
    nothing but wall-clock.
    """
    from ..eval.metrics import mask_iou_counts

    was_training = model.training
    prev_go = getattr(model, "grounding_only", None)
    model.eval()
    if prev_go is not None:
        model.grounding_only = True

    inter_sum = union_sum = 0.0
    per_image, n, empty = [], 0, 0
    try:
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            pred = model(batch["x_tilde"].to(device))["mask"].float()
            tgt = batch["mask"].to(device).float()
            inter, union = mask_iou_counts(pred, tgt, threshold)
            inter_sum += float(inter.sum())
            union_sum += float(union.sum())
            for a, b in zip(inter.tolist(), union.tolist()):
                if b == 0:
                    empty += 1
                    per_image.append(1.0)      # nothing predicted, nothing there
                else:
                    per_image.append(a / b)
            n += pred.shape[0]
    finally:
        model.train(was_training)
        if prev_go is not None:
            model.grounding_only = prev_go

    return {
        "iou": 1.0 if union_sum == 0 else inter_sum / union_sum,
        "iou_per_image": sum(per_image) / len(per_image) if per_image else 0.0,
        "iou_min": min(per_image) if per_image else 0.0,
        "n": n,
        "empty": empty,
    }


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EMA:
    """Exponential moving average of model parameters.

    `update()` MUST be called once per OPTIMIZER step, never per micro-batch.
    Calling it per micro-batch makes the effective decay 0.999^accum -- a
    silent, invisible change to the schedule (spec §8, check 8).  The engine
    enforces this by only calling it inside the accumulation branch.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self.n_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = min(self.decay, (1 + self.n_updates) / (10 + self.n_updates))  # warm-up
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(d).add_(p.detach(), alpha=1 - d)
        for s, p in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(p)
        self.n_updates += 1

    def state_dict(self):
        return {"shadow": self.shadow.state_dict(), "n_updates": self.n_updates,
                "decay": self.decay}

    def load_state_dict(self, sd):
        self.shadow.load_state_dict(sd["shadow"])
        self.n_updates = sd.get("n_updates", 0)


@dataclass
class CurriculumPhase:
    until_step: int
    patch: int
    micro_batch: int
    accum: int

    @property
    def effective_batch(self) -> int:
        return self.micro_batch * self.accum


# Spec §3 Stage 1.  Revised down from an earlier 384px/batch-4 plan that would
# OOM: IIRLab trained Histoformer at 128px batch 6 on ONE RTX 3090, and
# NCHU-CVLab's curriculum reached 288px only at micro-batch 1 across 4 GPUs.
STAGE1_CURRICULUM = [
    CurriculumPhase(80_000, 128, 8, 2),     # effective 16
    CurriculumPhase(150_000, 192, 4, 2),    # effective 8
    CurriculumPhase(200_000, 256, 2, 4),    # effective 8
]
STAGE2_CURRICULUM = [
    CurriculumPhase(100_000, 384, 1, 8),    # 448 on a 40/80 GB A100
]


def phase_for_step(step: int, curriculum: List[CurriculumPhase]) -> CurriculumPhase:
    for ph in curriculum:
        if step < ph.until_step:
            return ph
    return curriculum[-1]


@dataclass
class EngineConfig:
    lr: float = 3e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-4
    betas: tuple = (0.9, 0.999)
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    amp: bool = True
    amp_dtype: str = "bf16"
    # None = leave the model's own `use_checkpoint` (i.e. the YAML) alone.
    # A bool overrides it.  Previously this was a plain `True` default, which
    # silently overwrote whatever the config said.
    use_checkpoint: Optional[bool] = None
    total_steps: int = 200_000
    log_every: int = 100
    seed: int = 42
    # cosine-annealing warm restarts (Stage 2); 0 disables
    restart_period: int = 0
    # Spec §3 Stage 0: "unfreeze into joint training at LR/10 relative to the
    # backbone."  Stage 1 sets 0.1; Stage 0 (training Phi_M alone) and Stage 2
    # (fully joint) leave it at 1.0.
    grounding_lr_scale: float = 1.0


class Engine:
    """One optimizer step == `accum` micro-batches.  EMA and grad-clip happen
    once per optimizer step, after accumulation."""

    def __init__(self, model: nn.Module, criterion: nn.Module, cfg: EngineConfig,
                 device: torch.device | str = "cpu"):
        self.model, self.criterion, self.cfg = model, criterion, cfg
        self.device = torch.device(device)
        self.model.to(self.device)
        if cfg.use_checkpoint is not None and hasattr(model, "use_checkpoint"):
            model.use_checkpoint = cfg.use_checkpoint

        self.opt = torch.optim.AdamW(self._param_groups(model, cfg), lr=cfg.lr,
                                     betas=cfg.betas, weight_decay=cfg.weight_decay)
        self.ema = EMA(model, cfg.ema_decay)
        self.step = 0
        self._micro = 0

        cuda = self.device.type == "cuda"
        self.amp_enabled = bool(cfg.amp and cuda)          # AMP is a GPU path only
        self.amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.amp_enabled and self.amp_dtype is torch.float16)

    # ------------------------------------------------------------------
    @staticmethod
    def _param_groups(model: nn.Module, cfg: EngineConfig) -> List[dict]:
        """Two groups so Phi_M can hold a fixed LR ratio to the backbone.

        Spec §3 Stage 0 requires the grounding branch to enter joint training at
        LR/10 so the warm-started mask is REFINED rather than overwritten during
        Stage 1's most fragile phase.  The previous code set `g["lr"]` once on a
        single group and then had `_set_lr()` overwrite it on the very next
        optimizer step, so the ratio never existed.

        Each group carries its own `lr_scale`, and `_set_lr` multiplies the
        schedule by it, so the ratio is maintained for the whole run instead of
        for zero steps.
        """
        ground, backbone = [], []
        for name, p in model.named_parameters():
            (ground if name.startswith("grounding") else backbone).append(p)
        groups = [{"params": backbone, "lr": cfg.lr, "lr_scale": 1.0,
                   "name": "backbone"}]
        if ground:
            groups.append({"params": ground,
                           "lr": cfg.lr * cfg.grounding_lr_scale,
                           "lr_scale": cfg.grounding_lr_scale,
                           "name": "grounding"})
        return groups

    def lr_at(self, step: int) -> float:
        c = self.cfg
        if c.restart_period > 0:
            t = step % c.restart_period
            prog = t / max(1, c.restart_period)
        else:
            prog = min(1.0, step / max(1, c.total_steps))
        return c.min_lr + 0.5 * (c.lr - c.min_lr) * (1 + math.cos(math.pi * prog))

    def _set_lr(self):
        lr = self.lr_at(self.step)
        for g in self.opt.param_groups:
            g["lr"] = lr * g.get("lr_scale", 1.0)      # ratio held for every step
        return lr

    # ------------------------------------------------------------------
    def train_micro_batch(self, batch: Dict[str, torch.Tensor], accum: int = 1):
        """Run one micro-batch.  Returns (terms, did_optimizer_step)."""
        self.model.train()
        batch = {k: (v.to(self.device) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}

        with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype,
                            enabled=self.amp_enabled):
            out = self.model(batch["x_tilde"])
            loss, terms = self.criterion(out, batch, self.step)

        self.scaler.scale(loss / accum).backward()
        self._micro += 1

        stepped = False
        if self._micro % accum == 0:
            self._set_lr()
            if self.cfg.grad_clip > 0:
                self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.scaler.step(self.opt)
            self.scaler.update()
            self.opt.zero_grad(set_to_none=True)
            # EMA once per OPTIMIZER step -- spec §8 check 8
            self.ema.update(self.model)
            self.step += 1
            stepped = True
        return terms, stepped

    # ------------------------------------------------------------------
    def state_dict(self):
        return {"model": self.model.state_dict(), "opt": self.opt.state_dict(),
                "ema": self.ema.state_dict(), "scaler": self.scaler.state_dict(),
                "step": self.step}

    def load_state_dict(self, sd):
        self.model.load_state_dict(sd["model"])
        self.opt.load_state_dict(sd["opt"])
        self.ema.load_state_dict(sd["ema"])
        if sd.get("scaler") and sd["scaler"]:
            self.scaler.load_state_dict(sd["scaler"])
        else:
            print("Warning: GradScaler state missing from checkpoint. Re-initializing scaler.")
        self.step = sd["step"]
