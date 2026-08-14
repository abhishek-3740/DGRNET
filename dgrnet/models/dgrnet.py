"""
DGRNet -- Degradation-Grounded Restoration Network.  Plan step A7, spec §1.

    x~ --+--> Phi_M -----------------> M, trunk{full,half,quarter,eighth}
         |                                |
         |    (SFT conditioning) <--------+
         v                                |
      HTB encoder / latent  ->  NAFBlock decoder --+--> aux head -> x0_hat
                                                   |
                                                   +--> T (restored)
                                                          |
                        G = sigmoid(Conv3x3([M, F_dec]))  |
                        D = x~*(1-G) + T*G  <-------------+

Returns a dict so the loss can supervise all three heads:
    out    -- D,        supervised against b0
    aux_x0 -- x0_hat,   supervised against x0 (the intermediate degradation state)
    mask   -- M,        supervised against the normalised |x~ - x0|
    gate   -- G,        diagnostic only

EVERY output is produced at the PADDED resolution and then unpadded.  Nothing in
here may be resized straight to the unpadded (H, W): that squeezes the reflect
margin into the frame, and because the resulting SHAPE is still correct, no test
that checks shapes can see it (V15 checks values instead).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ..data.transforms import pad_to_multiple, unpad
from .blocks.htb import HistogramTransformerBlock
from .blocks.nafblock import NAFBlock
from .blocks.sft import SFT, AdaptiveGate
from .grounding import GroundingUNet

PAD_MULTIPLE = 32          # spec §1.2 -- see dgrnet/models/blocks/htb.py (i)


class CrudeSkip(nn.Module):
    """Spec §1.2: crude skip-connection from stage 2 onward, per Histoformer.

    A heavily downsampled view of the INPUT IMAGE is injected at each encoder
    level from level 2 down, so the encoder blocks only have to model the
    degradation *residual* rather than re-encode the scene content that is
    already available at the input.

    avgpool -> pointwise -> depthwise, exactly as specified.  ~7 k parameters
    across the three injection points, so it cannot move the budget.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.dw = nn.Conv2d(out_ch, out_ch, 3, 1, 1, groups=out_ch, bias=True)
        # zero the depthwise output so the skip starts as an exact no-op: adding
        # it cannot perturb a backbone that already trains, and it opens on its
        # own within one step (same one-step-delay pattern as the gate).
        nn.init.zeros_(self.dw.weight)
        nn.init.zeros_(self.dw.bias)

    def forward(self, img: torch.Tensor, hw) -> torch.Tensor:
        # adaptive_avg_pool2d, not a fixed stride: the target size is exact at
        # every level by construction (input is padded to 32) and stays exact if
        # the depth ever changes.
        return self.dw(self.pw(torch.nn.functional.adaptive_avg_pool2d(img, hw)))


class Down(nn.Module):
    """C @ HW  ->  2C @ HW/4.  Conv then pixel-unshuffle: parameter-cheap and
    free of the checkerboard artefacts a transposed conv introduces."""

    def __init__(self, c: int):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, c // 2, 3, 1, 1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class Up(nn.Module):
    """C @ HW  ->  C/2 @ 4HW."""

    def __init__(self, c: int):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, c * 2, 1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


class DGRNet(nn.Module):
    def __init__(self,
                 in_ch: int = 3,
                 width: int = 36,
                 enc_blocks: List[int] = (4, 4, 6),
                 latent_blocks: int = 8,
                 dec_blocks: List[int] = (6, 4, 4),
                 heads: List[int] = (1, 2, 4, 8),
                 ffn_expansion: float = 8.0 / 3.0,
                 ffn_full_width: bool = False,      # V17: upstream DGFF width
                 sft_placement: str = "both",       # 'enc' | 'dec' | 'both' | 'none'
                 grounding_width: int = 16,
                 crude_skip: bool = True,           # spec §1.2
                 norm: str = "layer",               # 'layer' | 'instance'
                 use_checkpoint: bool = False):
        super().__init__()
        assert sft_placement in ("enc", "dec", "both", "none"), sft_placement
        assert len(enc_blocks) == 3 and len(dec_blocks) == 3
        self.sft_placement = sft_placement
        self.use_checkpoint = use_checkpoint

        chans = [width, width * 2, width * 4, width * 8]        # 36 72 144 288
        self.chans = chans

        self.grounding = GroundingUNet(in_ch, grounding_width)
        tch = self.grounding.trunk_ch                            # 16 16 32 64
        # backbone level -> Phi_M trunk tap.  Resolutions match EXACTLY by
        # construction (spec §1.4); SFT asserts it rather than interpolating.
        self.trunk_key = ["P_full", "P_half", "P_quarter", "P_eighth"]
        trunk_c = [tch["full"], tch["half"], tch["quarter"], tch["eighth"]]

        self.intro = nn.Conv2d(in_ch, width, 3, 1, 1)

        # ---------------- encoder ----------------
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i, n in enumerate(enc_blocks):
            self.encoders.append(nn.ModuleList(
                [HistogramTransformerBlock(chans[i], heads[i], ffn_expansion,
                                           norm=norm, ffn_full_width=ffn_full_width)
                 for _ in range(n)]))
            self.downs.append(Down(chans[i]))

        self.latent = nn.ModuleList(
            [HistogramTransformerBlock(chans[3], heads[3], ffn_expansion,
                                       norm=norm, ffn_full_width=ffn_full_width)
             for _ in range(latent_blocks)])

        # ---------------- decoder ----------------
        # `norm` deliberately does NOT reach the NAFBlock decoder.  The case for
        # InstanceNorm is "divide out per-image brightness before the network
        # decides what the degradation is" -- that is an ENCODER job.  In the
        # decoder the same operation removes the absolute intensity the
        # reconstruction has to reproduce, and here it would do so downstream of
        # the global residual (`ending(f) + x_pad`), which is the only path
        # carrying it.  MSDT applies it decoder-side too, but its decoder is
        # transformer blocks doing a different job; do not copy that across.
        self.ups = nn.ModuleList()
        self.fuses = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i, n in enumerate(dec_blocks):           # level 3 -> 2 -> 1
            c_in, c_out = chans[3 - i], chans[2 - i]
            self.ups.append(Up(c_in))
            self.fuses.append(nn.Conv2d(c_out * 2, c_out, 1, bias=False))
            self.decoders.append(nn.ModuleList([NAFBlock(c_out) for _ in range(n)]))

        # ---------------- SFT ----------------
        use_enc = sft_placement in ("enc", "both")
        use_dec = sft_placement in ("dec", "both")
        self.sft_enc = nn.ModuleList(
            [SFT(trunk_c[i], chans[i]) for i in range(4)] if use_enc else [])
        # decoder levels are 3,2,1 -> trunk taps quarter, half, full
        self.sft_dec = nn.ModuleList(
            [SFT(trunk_c[2 - i], chans[2 - i]) for i in range(3)] if use_dec else [])

        # ---------------- crude skips (levels 2, 3, latent) ----------------
        # Spec §1.2: "from stage 2 onward".  Level 1 already sees the input
        # through `intro`, so injecting there would be redundant.
        self.crude = nn.ModuleList(
            [CrudeSkip(in_ch, chans[i]) for i in (1, 2, 3)] if crude_skip else [])

        self.ending = nn.Conv2d(width, in_ch, 3, 1, 1)
        # aux head sits on the level-2 decoder output (H/2, 72ch) -- spec §1.6
        self.aux_head = nn.Conv2d(chans[1], in_ch, 3, 1, 1)
        self.gate = AdaptiveGate(width)

        # Stage-0 fast path.  Phi_M is the only trainable module during the
        # grounding warm-up, so running 22 HTBs + 14 NAFBlocks per step buys
        # nothing but wall-clock -- the mask does not depend on any of them.
        # A flag rather than a separate wrapper module keeps the checkpoint a
        # drop-in for Stage 1.
        self.grounding_only = False

    # ------------------------------------------------------------------
    def _run(self, blocks, x):
        for blk in blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_pad, hw = pad_to_multiple(x, PAD_MULTIPLE)

        if self.grounding_only:                      # Stage 0 -- see __init__
            return {"mask": unpad(self.grounding(x_pad)["mask"], hw)}

        g = self.grounding(x_pad)
        mask = g["mask"]
        trunk = [g[k] for k in self.trunk_key]

        f = self.intro(x_pad)
        skips = []
        for i, enc in enumerate(self.encoders):
            if self.crude and i >= 1:                    # stage 2 onward
                f = f + self.crude[i - 1](x_pad, f.shape[-2:])
            if self.sft_enc:
                f = self.sft_enc[i](f, trunk[i])
            f = self._run(enc, f)
            skips.append(f)
            f = self.downs[i](f)

        if self.crude:
            f = f + self.crude[2](x_pad, f.shape[-2:])
        if self.sft_enc:
            f = self.sft_enc[3](f, trunk[3])
        f = self._run(self.latent, f)

        aux = None
        for i, dec in enumerate(self.decoders):
            f = self.ups[i](f)
            f = self.fuses[i](torch.cat([f, skips[2 - i]], dim=1))
            f = self._run(dec, f)
            if self.sft_dec:
                f = self.sft_dec[i](f, trunk[2 - i])
            if i == 1:                                   # level-2 decoder, H/2
                aux = self.aux_head(f)

        t = self.ending(f) + x_pad                       # global residual
        out, gate = self.gate(x_pad, t, mask, f)

        # AUX MUST BE UPSAMPLED TO THE *PADDED* SIZE, THEN UNPADDED -- never
        # resized straight to `hw`.  `aux` lives at padded-H/2; interpolating it
        # to the unpadded (H, W) squeezes the reflect-padded margin into the
        # frame, so L_aux is supervised against an x0 that is spatially offset
        # from the prediction.  Invisible at 128/192/256 px (all multiples of
        # 32, no padding) and silently wrong at 720x480, which pads to 736.
        aux = torch.nn.functional.interpolate(
            aux, size=x_pad.shape[-2:], mode="bilinear", align_corners=False)

        return {
            "out": unpad(out, hw),
            "aux_x0": unpad(aux, hw),
            "mask": unpad(mask, hw),
            "gate": unpad(gate, hw),
            "t_raw": unpad(t, hw),
        }

    # ------------------------------------------------------------------
    def param_report(self) -> Dict[str, int]:
        def n(m):
            return sum(p.numel() for p in m.parameters())
        enc = sum(n(b) for lvl in self.encoders for b in lvl) + sum(n(d) for d in self.downs)
        return {
            "encoder_htb": sum(n(b) for lvl in self.encoders for b in lvl),
            "latent_htb": sum(n(b) for b in self.latent),
            "decoder_naf": sum(n(b) for lvl in self.decoders for b in lvl),
            "grounding": n(self.grounding),
            "sft": sum(n(m) for m in self.sft_enc) + sum(n(m) for m in self.sft_dec),
            "gate": n(self.gate),
            "aux_head": n(self.aux_head),
            "crude_skip": sum(n(c) for c in self.crude),
            "resample_fuse_io": (sum(n(d) for d in self.downs) + sum(n(u) for u in self.ups)
                                 + sum(n(f) for f in self.fuses) + n(self.intro) + n(self.ending)),
            "TOTAL": n(self),
        }


def build_dgrnet(cfg: Optional[dict] = None) -> DGRNet:
    return DGRNet(**(cfg or {}))
