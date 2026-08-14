"""
Histogram Transformer Block: DHSA + DGFF.  Plan step A5, spec §1.2.

This is the highest-risk file in the project.  Every one of the failure modes
below produces plausible-looking output and trains to a *worse* optimum without
raising an error, so each is guarded by an assertion or a structural choice
rather than by care.

V17 NOTE -- THIS FILE WAS CORRECTED AGAINST THE UPSTREAM SOURCE.
`tests/test_v17_reference_equivalence.py` weight-copies our DHSA/DGFF onto
`Histoformer/basicsr/models/archs/histoformer_arch.py` and diffs the tensors.
Before that suite existed, four divergences had gone unnoticed because every
other check is structural (shapes, finiteness, dtype) and a wrong-but-consistent
block passes all of them:

    * a dr_pw/dr_dw conv pair upstream does not have (853,488 params, 7.77 %)
    * the spatial pre-sort was never undone, so the attention output was
      spatially permuted relative to the tensor the residual adds it to
    * `bins` was a free hyperparameter; upstream has no such thing -- the bin
      factor IS num_heads, and it is folded into the CHANNEL axis
    * plain softmax instead of upstream's softmax_1

All four are now fixed and pinned by numerical equivalence, not by reading.

THE HARD REQUIREMENTS (plan §4.1):

(i)   Divisibility is structural, never patched with sequence padding.
      HW must divide by `factor` (== num_heads, <= 8) at every level.  Pad-to-32
      is load-bearing for the ATTENTION, not just for the three downsamples --
      measured over the V12 test sizes::

          pad to  8 -> factor 1 OK; factors 2, 4, 8 ALL fail
                       (129x193 -> 136x200 -> 17x25 at level 3, HW=425)
          pad to 32 -> factors 1, 2, 4, 8 all OK at all four levels

      Upstream instead F.pads the flattened sequence with CONSTANT ZERO and
      relies on softmax_1 to keep it finite.  An earlier note here claimed
      padding "drags in the softmax([-inf,...]) = NaN path" -- that describes a
      MASKING approach upstream does not use, and was wrong about upstream.  The
      pad-to-32 conclusion stands; only that one justification for it was bad.

(ii)  torch.sort(..., stable=True), always.  The default is stable=False, which
      leaves tie order unspecified.  Gradient checkpointing recomputes the
      forward during backward; an unstable sort can return a DIFFERENT
      permutation on recompute, so gradients get computed against a different
      ordering than the forward used.  Silently wrong.

(iii) The sort runs in fp32 even under AMP.  Measured on a 36x64x64 map::

          fp32    146,830 unique values / 147,456   (626 tied)
          bf16      1,354 unique values / 147,456   (146,102 tied -- 99.1 %)

      bf16 collapses the feature map to ~1.3 k levels.  That does not merely
      destabilise the ordering -- it DESTROYS the mechanism, because DHSA's
      whole premise is that bins correspond to intensity structure.  Everything
      downstream of the sort may stay in bf16.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

def _round8(v: int) -> int:
    return max(8, int(round(v / 8.0)) * 8)


class DHSA(nn.Module):
    """Dynamic-range Histogram Self-Attention.

    Structurally identical to Histoformer's `Attention_histogram`; V17 proves it
    by weight-copy and tensor diff.  Submodule names deliberately match upstream
    (`qkv`, `qkv_dwconv`, `project_out`, `temperature`) so a state dict moves
    between the two without a mapping table.

    THE MECHANISM, in the order it happens:

    1. Sort the FIRST HALF of the channels spatially -- along -2, then -1 -- so
       a plain convolution afterwards operates across similar *intensities*
       rather than spatial neighbours.  Keep both permutations; step 6 undoes
       them.  There is NO separate "dynamic-range convolution" module: the
       1x1 -> 3x3-depthwise that the spec described as one IS `qkv`/`qkv_dwconv`.
       Building both was a 853,488-parameter duplication (7.77 % of the model).

    2. qkv -> chunk(5): two Q-K pairs and one V.

    3. Sort V by intensity along the flattened HW; gather Q1,K1,Q2,K2 with the
       SAME permutation so every tensor is in histogram order.

    4. Two reshapes of the same sorted sequence (see `_reshape_attn`):
         BHR -- HW read as (factor, hw): strided grouping  -> long-range
         FHR -- HW read as (hw, factor): contiguous grouping -> fine-grained
       In BOTH, `factor` is folded into the CHANNEL axis, so attention is one
       (head_dim*factor)^2 transposed matrix per head -- NOT one attention per
       bin.  `factor` is num_heads; upstream has no free `bins` hyperparameter
       and neither do we any more.

    5. Combine multiplicatively (A_B * A_F), unsort the intensity permutation,
       project out.

    6. Undo the step-1 spatial sort on the first half of the channels.  Omitting
       this leaves the attention output spatially permuted relative to the
       tensor the block's residual adds it to.  It raises no error and every
       shape check still passes.
    """

    def __init__(self, dim: int, num_heads: int, bias: bool = True):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} must divide num_heads {num_heads}"
        # NOTE: no constraint on head_dim parity.  An earlier version asserted
        # `(dim // num_heads) % 2 == 0`, reasoning that the c//2 channel split
        # had to stay head-aligned.  It does not -- the split feeds the spatial
        # sort, which is per-channel and knows nothing about heads -- and
        # upstream has no such constraint.  It rejected dim=36 with 4 heads.
        self.dim, self.num_heads = dim, num_heads
        self.factor = num_heads          # upstream: self.factor = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        # two Q-K pairs (2*dim each) + one V (dim) = 5*dim
        self.qkv = nn.Conv2d(dim, dim * 5, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 5, dim * 5, 3, 1, 1, groups=dim * 5,
                                    bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    # -- requirement (ii)+(iii): stable, fp32, autocast-proof -------------
    @staticmethod
    def _stable_sort_fp32(x: torch.Tensor, dim: int):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.sort(x.float(), dim=dim, stable=True)

    @staticmethod
    def _softmax_1(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """exp(x) / (sum(exp(x)) + 1)  -- upstream's `softmax_1`.

        The extra 1 in the denominator lets a row attend to NOTHING (its outputs
        go to zero) instead of being forced to distribute a full unit of
        attention mass.  Rows sum to < 1 by construction; that is intended.

        Computed with the row max shifted out, which upstream does not do: its
        `x.exp()` overflows to inf once a logit passes ~88 in fp32, and
        `temperature` is learnable and unbounded.  Shifting is exactly equal --
        the constant 1 becomes exp(-m) -- and cannot overflow.
        """
        m = x.max(dim, keepdim=True).values
        e = (x - m).exp()
        return e / (e.sum(dim, keepdim=True) + (-m).exp())

    def _reshape_attn(self, q, k, v, if_box: bool):
        """Transposed attention with the bin factor folded into the channels.

        Input tensors are (b, c, HW) in histogram order.  Upstream expresses the
        reshape in einops as::

            BHR  "b (head c) (factor hw) -> b head (c factor) hw"
            FHR  "b (head c) (hw factor) -> b head (c factor) hw"

        Written here with reshape/permute so the project keeps zero dependency
        on einops.  BHR is a pure reshape (the axes already nest in the right
        order); FHR needs one transpose because `factor` is the INNER axis of HW
        there and has to move next to the channels.
        """
        b, c, n = q.shape
        f, nh = self.factor, self.num_heads
        hd = c // nh                                   # head_dim
        hw = n // f

        def to_tar(t):
            if if_box:                                 # (head c) (factor hw)
                return t.reshape(b, nh, hd * f, hw)
            # (head c) (hw factor) -> swap hw/factor, then merge factor into c
            return t.reshape(b, nh, hd, hw, f).permute(0, 1, 2, 4, 3) \
                    .reshape(b, nh, hd * f, hw)

        def to_ori(t):
            if if_box:
                return t.reshape(b, c, n)
            return t.reshape(b, nh, hd, f, hw).permute(0, 1, 2, 4, 3) \
                    .reshape(b, c, n)

        q, k, v = to_tar(q), to_tar(k), to_tar(v)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = self._softmax_1(attn, dim=-1)
        return to_ori(attn @ v)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        hw = h * w
        # requirement (i): structural, not patched.  Cannot fire for any
        # supported head count once the input is padded to 32.
        assert hw % self.factor == 0, (
            f"HW={hw} ({h}x{w}) not divisible by factor={self.factor}. Pad the "
            f"INPUT to a multiple of 32 (dgrnet.data.transforms.pad_to_multiple), "
            f"do not pad the attention sequence.")

        # ---- 1. spatial sort of the first half (upstream order: -2 then -1) --
        # Upstream writes this back with `x[:, :c//2] = x_sort`, mutating the
        # CALLER's tensor.  We rebuild instead; V17 asserts we leave x untouched.
        half = c // 2
        s, idx_h = self._stable_sort_fp32(x[:, :half], dim=-2)
        s, idx_w = self._stable_sort_fp32(s, dim=-1)
        x = torch.cat([s.to(x.dtype), x[:, half:]], dim=1)

        # ---- 2. qkv --------------------------------------------------------
        qkv = self.qkv_dwconv(self.qkv(x))
        q1, k1, q2, k2, v = qkv.chunk(5, dim=1)

        # ---- 3. intensity sort; gather Q/K with the SAME permutation -------
        v, idx = self._stable_sort_fp32(v.reshape(b, c, hw), dim=-1)
        v = v.to(x.dtype)

        def take(t):
            return torch.gather(t.reshape(b, c, hw), -1, idx)

        q1, k1, q2, k2 = take(q1), take(k1), take(q2), take(k2)

        # ---- 4/5. BHR and FHR, unsort each, combine ------------------------
        out1 = self._reshape_attn(q1, k1, v, True)
        out2 = self._reshape_attn(q2, k2, v, False)
        # Unsorting each branch then multiplying is what upstream does.  It is
        # equivalent to multiplying then unsorting once -- the same permutation
        # applied to both factors -- but kept in this order to stay diffable
        # against the reference.
        out1 = out1.scatter(-1, idx, out1)
        out2 = out2.scatter(-1, idx, out2)
        out = self.project_out((out1 * out2).reshape(b, c, h, w))

        # ---- 6. undo the step-1 spatial sort -------------------------------
        first = out[:, :half]
        first = first.scatter(-1, idx_w, first)
        first = first.scatter(-2, idx_h, first)
        return torch.cat([first, out[:, half:]], dim=1)


class DGFF(nn.Module):
    """Dual-scale Gated Feed-Forward.

    1x1 expand -> pixel-shuffle -> [5x5 dw || 3x3 dilated dw] -> Mish gate ->
    unshuffle -> 1x1 project.

    The pixel-shuffle is what makes this CHEAP, not expensive: it trades a 4x
    channel reduction for 4x the spatial extent, so the depthwise convolutions
    run on dim*r/8 channels instead of dim*r.

    WIDTH -- `full_width` (V17).  Upstream's `project_in` emits
    `hidden_features*2`; ours emits `h`.  At the same nominal expansion our
    block is therefore EXACTLY HALF the reference width -- measured ratio
    1.998x, and our DGFF at expansion E is bit-identical to upstream's
    FeedForward at E/2.

    `full_width=True` restores upstream's width exactly.  It is NOT the default,
    because it is a budget decision rather than a bug fix:

        real Histoformer, its own default dim=48   -> 29.868 M   (measured)
        real Histoformer at dim=30                 -> 11.786 M   (measured)

    The spec cites IIRLab's "11.69 M stock Histoformer", which corresponds to
    dim=30 with FULL-width DGFF -- not to width 36 with half-width DGFF.  Going
    full width at our width=36 costs ~+3.3 M and lands ~19 % over the 11.29 M
    target, so the two ways to be consistent are (a) keep half width at 36, or
    (b) go full width and drop the backbone width toward 30.  That is a Gate-1
    question; sweep it at B3 next to `norm` and `sft_placement`.
    """

    def __init__(self, dim: int, expansion: float = 8.0 / 3.0, bias: bool = True,
                 full_width: bool = False):
        super().__init__()
        h = _round8(dim * expansion)
        assert h % 8 == 0, h
        if full_width:
            h *= 2                       # upstream: project_in -> hidden*2
        self.h = h
        self.full_width = full_width
        br = h // 8                                          # per-branch channels
        self.project_in = nn.Conv2d(dim, h, 1, bias=bias)
        self.shuffle = nn.PixelShuffle(2)
        self.dw5 = nn.Conv2d(br, br, 5, 1, 2, groups=br, bias=bias)
        self.dw3d = nn.Conv2d(br, br, 3, 1, 2, dilation=2, groups=br, bias=bias)
        self.unshuffle = nn.PixelUnshuffle(2)
        self.project_out = nn.Conv2d(h // 2, dim, 1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.shuffle(self.project_in(x))                 # (b, h/4, 2H, 2W)
        a, b = x.chunk(2, dim=1)                             # (b, h/8, 2H, 2W) each
        x = F.mish(self.dw3d(b)) * self.dw5(a)               # gate
        return self.project_out(self.unshuffle(x))           # (b, dim, H, W)


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for (B,C,H,W).  Same convention as
    stage2_Refiner/models/nafnet_refiner.py so encoder and decoder normalise
    identically."""

    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


VALID_NORMS = ("layer", "instance")


def make_norm(c: int, kind: str = "layer") -> nn.Module:
    """Normalisation for the transformer blocks.

    'layer'     -- LayerNorm2d above: per-PIXEL statistics across channels.
                   The verified default; every V1-V15 number was measured with it.
    'instance'  -- InstanceNorm2d(affine=True): per-CHANNEL statistics across
                   space, i.e. each image normalised by its own mean/variance.

    The 'instance' option is ported from the MSDT/Rain-SVNIT variant, whose
    argument is Day/Night illumination shift: a night frame and a day frame have
    wildly different intensity distributions, so a norm that does not divide them
    out spends capacity encoding "this scene is bright" instead of "this is a
    raindrop".

    BE PRECISE ABOUT WHAT THE SWAP BUYS, because the obvious version of the claim
    is false.  LayerNorm2d is ALREADY invariant to a uniform brightness change:
    add a constant to every channel and its per-pixel mean shifts by the same
    constant, which cancels.  Measured -- max|delta| = 0.0 for a +0.7 offset.
    So "InstanceNorm handles dim night scenes" is not by itself a reason.

    The difference is PER-CHANNEL affine changes.  Under x'[c] = g[c]*x[c] + a[c]:

        LayerNorm2d    subtracts mean_c(x), so a[c] - mean(a) SURVIVES  -> not invariant
        InstanceNorm2d subtracts each channel's own mean and divides by its own
                       std, so g and a both cancel                     -> invariant

    That is the real day/night difference: not uniform dimming but a colour cast
    (sodium street lighting is red-heavy and blue-starved) plus a per-channel
    contrast change.  V16 tests exactly this distinction rather than the uniform
    offset, which would pass for both and prove nothing.

    UNMEASURED.  This is a hypothesis with a plausible mechanism, not a result.
    It is deliberately NOT the default: flipping it would silently invalidate the
    existing baseline and make the A/B impossible.  Sweep it at B3 alongside
    `sft_placement`, and keep whichever wins Gate 1.
    """
    if kind == "layer":
        return LayerNorm2d(c)
    if kind == "instance":
        # affine=True keeps the learnable per-channel scale/shift, so this is a
        # drop-in swap for LayerNorm2d's weight/bias -- same parameter count.
        return nn.InstanceNorm2d(c, affine=True)
    raise ValueError(f"norm must be one of {VALID_NORMS}, got {kind!r}")


class HistogramTransformerBlock(nn.Module):
    """F <- F + DHSA(N(F));  F <- F + DGFF(N(F)).

    Matches upstream `TransformerBlock` exactly, with one deliberate addition:
    upstream's LayerNorm has its `weight`/`bias` COMMENTED OUT in the published
    source, i.e. zero learnables.  `make_norm` gives us an affine norm.  Kept --
    it is strictly more expressive and costs 2*dim.
    """

    def __init__(self, dim: int, num_heads: int,
                 expansion: float = 8.0 / 3.0, bias: bool = True,
                 norm: str = "layer", ffn_full_width: bool = False):
        super().__init__()
        self.norm1, self.norm2 = make_norm(dim, norm), make_norm(dim, norm)
        self.attn = DHSA(dim, num_heads, bias)
        self.ffn = DGFF(dim, expansion, bias, full_width=ffn_full_width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))
