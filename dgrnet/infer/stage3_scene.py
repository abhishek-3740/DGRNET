"""
Stage 3 -- scene-level pseudo-GT and transductive adaptation.  Plan A12, spec §3.

THE HIGHEST-VALUE STAGE.  NTIRE 2026 ranks 1-6 all run a variant; H3FC2Z
documented +0.84 score from fusion alone (RDDM 31.72 -> 32.56).  Raindrop
Clarity was captured on a stationary pan-tilt platform, so frames within a scene
share a pixel-aligned background while raindrops move -- median aggregation
cancels the drops and keeps the background.

    WARNING: this trains at inference time.  Legitimate for benchmark scoring,
    INADMISSIBLE for deployment (a moving vehicle has no scene-mate frames).
    Always report Stage-2 and Stage-3 numbers as separate rows; the delta is the
    value of the capture protocol, not of the model.
"""
from __future__ import annotations

import copy
from typing import Callable, Dict, List, Optional

import torch
import torch.nn.functional as F

from ..losses.terms import CharbonnierLoss, gaussian_blur
from .ensemble import predict


@torch.no_grad()
def scene_pseudo_gt(preds: torch.Tensor, tau_v: float = 0.01,
                    smooth_sigma: float = 2.0):
    """Median pseudo-GT + a SOFT confidence blend.

    preds : (N, C, H, W) -- per-frame predictions for one scene.
    Returns (pseudo_gt, blend_weight) both (C,H,W) / (1,H,W).

    Two details that matter (spec §3 step 4):

    * **Soft, never a hard switch.**  Thresholding the variance and switching
      between the fused result and the per-frame prediction stitches two
      DIFFERENT images along a binary boundary, producing visible hard-edged
      seams around every moving object.  ``W = exp(-V/tau)`` blends continuously
      and has the right limits: perfect agreement (V->0) trusts the fusion
      fully, strong disagreement falls back entirely to the single frame.
    * **Smooth the variance first.**  A raw per-pixel variance field is
      high-frequency, so an unsmoothed W trades hard seams for shimmer.
    """
    if preds.shape[0] == 1:
        # A scene of one frame has nothing to fuse.  Fall through rather than
        # crash the median (plan §4.3).
        return preds[0], torch.zeros_like(preds[0][:1])

    med = preds.median(0).values                          # (C,H,W)
    var = preds.var(0, unbiased=False).mean(0, keepdim=True)   # (1,H,W)
    var = gaussian_blur(var.unsqueeze(0), ksize=int(2 * round(3 * smooth_sigma) + 1),
                        sigma=smooth_sigma).squeeze(0)
    w = torch.exp(-var / max(tau_v, 1e-8))
    return med, w.clamp(0, 1)


@torch.no_grad()
def fuse_scene(preds: torch.Tensor, tau_v: float = 0.01, smooth_sigma: float = 2.0):
    """Per-frame outputs blended toward the scene median by confidence."""
    med, w = scene_pseudo_gt(preds, tau_v, smooth_sigma)
    return w.unsqueeze(0) * med.unsqueeze(0) + (1 - w.unsqueeze(0)) * preds, med, w


def adapt_to_scene(model, frames: torch.Tensor, pseudo_gt: torch.Tensor,
                   weight: torch.Tensor, steps: int = 300, lr: float = 1e-5,
                   device: str = "cpu", micro_batch: int = 1,
                   log: Optional[Callable] = None):
    """Transductive fine-tune on ONE scene.

    A FRESH COPY of the weights per scene -- scenes must not contaminate each
    other.  Charbonnier only: the pseudo-GT is not clean enough to justify
    perceptual or structural terms on top of it.

    The confidence weight also gates the *loss*, so the model is not trained to
    reproduce the median in regions where the frames disagree (moving content).

    FRAMES ARE PROCESSED IN MICRO-BATCHES AND ACCUMULATED, never in one forward.
    A real Raindrop Clarity scene is tens of frames at 720x480; putting all of
    them through a checkpointed transformer backbone in a single call OOMs on
    the first step of Stage 3.  Accumulating `n_frames / micro_batch` backwards
    and stepping once per iteration is mathematically the same update (the loss
    is scaled by each chunk's share of the frames) at a fraction of the peak
    memory.
    """
    local = copy.deepcopy(model).to(device).train()
    opt = torch.optim.AdamW(local.parameters(), lr=lr)
    char = CharbonnierLoss()
    n = frames.shape[0]
    tgt_1 = pseudo_gt.unsqueeze(0).to(device)          # (1,C,H,W), broadcasts
    w = weight.unsqueeze(0).to(device)

    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        running = 0.0
        for j in range(0, n, micro_batch):
            chunk = frames[j:j + micro_batch].to(device)
            out = local(chunk)["out"]
            share = chunk.shape[0] / n                 # exact frame-count weighting
            loss = char(out * w, tgt_1.expand_as(out) * w) * share
            loss.backward()
            running += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(local.parameters(), 1.0)
        opt.step()
        if log and (i % 50 == 0 or i == steps - 1):
            log(i, running)
    return local.eval()


@torch.no_grad()
def infer_scene(model, frames: torch.Tensor, tta: bool = True,
                scales=(1.0, 0.8, 1.2), device: str = "cpu") -> torch.Tensor:
    return torch.cat([predict(model, frames[i:i + 1].to(device), tta=tta, scales=scales)
                      for i in range(frames.shape[0])], 0)


def stage3(model, scenes: Dict[str, torch.Tensor], tta: bool = True,
           scales=(1.0, 0.8, 1.2), adapt_steps: int = 300, lr: float = 1e-5,
           tau_v: float = 0.01, device: str = "cpu", micro_batch: int = 1,
           verbose: bool = True) -> Dict[str, torch.Tensor]:
    """Full Stage-3 pass.  `scenes` maps scene_id -> (N,C,H,W) input frames.

    Scene identity MUST come from the dataset's directory structure, never from
    image similarity (plan §4.3).
    """
    results = {}
    for sid, frames in scenes.items():
        n = frames.shape[0]
        preds = infer_scene(model, frames, tta, scales, device)          # 1) + 2)
        if n == 1 or adapt_steps == 0:
            fused, med, w = fuse_scene(preds, tau_v)
            results[sid] = fused
            if verbose:
                print(f"    scene {sid}: {n} frame(s) -- fusion only")
            continue

        med, w = scene_pseudo_gt(preds, tau_v)                            # 3) + 4)
        if verbose:
            print(f"    scene {sid}: {n} frames, mean confidence {float(w.mean()):.3f}")
        local = adapt_to_scene(model, frames, med, w, adapt_steps, lr, device,
                               micro_batch=micro_batch)                   # 5)
        preds2 = infer_scene(local, frames, tta, scales, device)          # 6)
        fused, _, _ = fuse_scene(preds2, tau_v)
        results[sid] = fused
    return results
