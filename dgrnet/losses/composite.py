"""
DGRLoss -- the composite objective.  Plan step A8, spec §2.

    L = phi1 + phi2 + phi3(t) + L_aux + L_mask

Static weights.  Dynamic/uncertainty weighting is deliberately rejected: it adds
tuning surface for no demonstrated gain (MMAIrider's uncertainty-NLL variant
landed 13/17 in NTIRE 2026).

The perceptual group is RAMPED IN, not on from step 0.  Starting perceptual
losses at step 0 degrades PSNR convergence, and PSNR is 70 % of our gap to rank 1
(+1 dB PSNR = +1.00 score, -0.05 LPIPS = +0.25).  PolyRain and Just JiT both
introduce them late.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .terms import CharbonnierLoss, FFTLoss, LoGLoss, MaskLoss, MSSSIMLoss, PearsonLoss


class DGRLoss(nn.Module):
    """Returns (total, per_term_dict).  Per-term values are always logged: spec
    §8 check 7 exists so a term dominating is caught before the architecture is
    blamed."""

    def __init__(self,
                 w_char: float = 1.00,
                 w_log: float = 0.05,
                 w_ssim: float = 0.10,
                 w_fft: float = 0.01,
                 w_lpips: float = 0.10,
                 w_corr: float = 0.05,
                 w_aux: float = 0.30,
                 w_mask: float = 0.10,
                 w_mask_late: float = 0.02,
                 mask_decay_step: int = 30_000,
                 ramp_start: int = 30_000,
                 ramp_end: int = 50_000,
                 use_lpips: bool = False):
        super().__init__()
        self.w = dict(char=w_char, log=w_log, ssim=w_ssim, fft=w_fft,
                      lpips=w_lpips, corr=w_corr, aux=w_aux)
        self.w_mask, self.w_mask_late = w_mask, w_mask_late
        self.mask_decay_step = mask_decay_step
        self.ramp_start, self.ramp_end = ramp_start, ramp_end

        self.char = CharbonnierLoss()
        self.log = LoGLoss()
        self.ssim = MSSSIMLoss()
        self.fft = FFTLoss()
        self.corr = PearsonLoss()
        self.mask = MaskLoss()

        self.use_lpips = use_lpips
        self._lpips = None          # lazy: the package downloads weights on first use

    # ------------------------------------------------------------------
    def lambda_p(self, step: int) -> float:
        """0 before ramp_start, linear to 1 by ramp_end."""
        if step < self.ramp_start:
            return 0.0
        if step >= self.ramp_end:
            return 1.0
        return (step - self.ramp_start) / float(self.ramp_end - self.ramp_start)

    def mask_weight(self, step: int) -> float:
        return self.w_mask if step < self.mask_decay_step else self.w_mask_late

    def _lpips_fn(self, device):
        if self._lpips is None:
            import lpips                                   # noqa: F401
            self._lpips = lpips.LPIPS(net="alex", verbose=False).to(device)
            for p in self._lpips.parameters():
                p.requires_grad_(False)
        return self._lpips

    # ------------------------------------------------------------------
    def forward(self, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor],
                step: int = 0) -> tuple:
        # Stage 0 runs the model in `grounding_only` mode, which emits a mask and
        # nothing else.  Every image term is then skipped rather than the caller
        # needing a second loss class.
        pred = out.get("out")
        b0 = batch.get("b0")
        image_terms = pred is not None and b0 is not None
        terms: Dict[str, float] = {}
        total = (pred if pred is not None else out["mask"]).new_zeros(())

        def add(name: str, value: torch.Tensor, weight: float):
            nonlocal total
            if weight == 0.0:
                terms[name] = 0.0
                return
            total = total + weight * value
            terms[name] = float(value.detach())

        # -- phi1 : fidelity ------------------------------------------------
        if image_terms:
            add("char", self.char(pred, b0), self.w["char"])
            add("log", self.log(pred, b0), self.w["log"])

            # -- phi2 : structure & spectrum -------------------------------
            add("ssim", self.ssim(pred, b0), self.w["ssim"])
            add("fft", self.fft(pred, b0), self.w["fft"])

        # -- phi3 : perception (ramped) ------------------------------------
        lam = self.lambda_p(step)
        terms["lambda_p"] = lam
        if lam > 0 and image_terms:
            add("corr", self.corr(pred, b0), self.w["corr"] * lam)
            if self.use_lpips:
                fn = self._lpips_fn(pred.device)
                add("lpips", fn(pred * 2 - 1, b0 * 2 - 1).mean(), self.w["lpips"] * lam)
            else:
                terms["lpips"] = 0.0
        else:
            terms["corr"] = terms["lpips"] = 0.0

        # -- auxiliary: the operator decomposition -------------------------
        # For BACKGROUND-focused pairs x0 == b0, so this head is supervised on
        # every sample and the network learns on its own that the second half of
        # the decoder should be near-identity for those.  No focus classifier.
        if "aux_x0" in out and "x0" in batch:
            add("aux", self.char(out["aux_x0"], batch["x0"]), self.w["aux"])

        # -- mask ----------------------------------------------------------
        if "mask" in out and "mask" in batch:
            add("mask", self.mask(out["mask"], batch["mask"]), self.mask_weight(step))

        terms["total"] = float(total.detach())
        return total, terms
