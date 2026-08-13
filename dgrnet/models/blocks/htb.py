"""
Histogram Transformer Block: DHSA + DGFF.  Plan step A5, spec §1.2.

This is the highest-risk file in the project.  Every one of the failure modes
below produces plausible-looking output and trains to a *worse* optimum without
raising an error, so each is guarded by an assertion or a structural choice
rather than by care.

THE THREE HARD REQUIREMENTS (plan §4.1):

(i)   Bin divisibility is structural, never patched with sequence padding.
      HW must divide by `bins` at every level.  Measured::

          input padded to a multiple of  8 -> works for bins in {}       <- broken for ALL
          input padded to a multiple of 32 -> works for bins in {4,8,16}

      So the network pads its input to 32 (see dgrnet/data/transforms.py) and
      constrains bins to {4,8,16}.  No padded elements exist, so no attention
      mask is needed -- and the softmax([-inf,...]) = NaN path that an
      all-padding bin would create can never be reached.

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

VALID_BINS = (4, 8, 16)


def _round8(v: int) -> int:
    return max(8, int(round(v / 8.0)) * 8)


class DHSA(nn.Module):
    """Dynamic-range Histogram Self-Attention.

    Attention is transposed (channel-wise, Restormer-style) but computed
    INDEPENDENTLY WITHIN EACH BIN, which keeps it O(head_dim^2 * HW) -- linear
    in pixels -- while giving the receptive field a *dynamic range* rather than
    a spatial extent.
    """

    def __init__(self, dim: int, num_heads: int, bins: int = 8, bias: bool = True):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} must divide num_heads {num_heads}"
        assert bins in VALID_BINS, f"bins must be one of {VALID_BINS}, got {bins}"
        self.dim, self.num_heads, self.bins = dim, num_heads, bins
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        # dynamic-range convolution
        self.dr_pw = nn.Conv2d(dim, dim, 1, bias=bias)
        self.dr_dw = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=bias)

        # two Q-K pairs (2*dim each) + one V (dim) = 5*dim
        self.qkv_pw = nn.Conv2d(dim, dim * 5, 1, bias=bias)
        self.qkv_dw = nn.Conv2d(dim * 5, dim * 5, 3, 1, 1, groups=dim * 5, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    # -- requirement (ii)+(iii): stable, fp32, autocast-proof -------------
    @staticmethod
    def _stable_sort_fp32(x: torch.Tensor, dim: int):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.sort(x.float(), dim=dim, stable=True)

    def _dynamic_range_conv(self, x: torch.Tensor) -> torch.Tensor:
        """Sort half the channels horizontally then vertically, so a plain
        convolution operates across similar *intensities* instead of spatial
        neighbours."""
        f1, f2 = x.chunk(2, dim=1)
        f1 = self._stable_sort_fp32(f1, dim=-1).values      # horizontal
        f1 = self._stable_sort_fp32(f1, dim=-2).values      # vertical
        f1 = f1.to(x.dtype)
        return self.dr_dw(self.dr_pw(torch.cat([f1, f2], dim=1)))

    def _bin_attend(self, q, k, v, n_bins: int, n_elem: int):
        """Transposed attention inside each bin.

        q,k,v : (B, heads, head_dim, HW).  Reshaped to (B, heads, n_bins,
        head_dim, n_elem); attention is (head_dim x head_dim) per bin.
        """
        b, h, d, _ = q.shape
        shape = (b, h, d, n_bins, n_elem)
        q = q.reshape(shape).permute(0, 1, 3, 2, 4)          # B,h,bins,d,n
        k = k.reshape(shape).permute(0, 1, 3, 2, 4)
        v = v.reshape(shape).permute(0, 1, 3, 2, 4)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature.view(1, h, 1, 1, 1)
        attn = attn.softmax(dim=-1)
        out = attn @ v                                       # B,h,bins,d,n
        return out.permute(0, 1, 3, 2, 4).reshape(b, h, d, n_bins * n_elem)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        hw = h * w
        B = self.bins
        # requirement (i): structural, not patched.  If this fires the input was
        # padded to 8 instead of 32 -- fix the padding, never pad the sequence.
        assert hw % B == 0, (
            f"HW={hw} ({h}x{w}) not divisible by bins={B}. Pad the INPUT to a "
            f"multiple of 32 (dgrnet.data.transforms.pad_to_multiple), do not "
            f"pad the attention sequence.")

        feat = self._dynamic_range_conv(x)
        qkv = self.qkv_dw(self.qkv_pw(feat))
        q1, k1, q2, k2, v = qkv.chunk(5, dim=1)              # each (b, dim, h, w)

        # ---- sort V by intensity; gather Q/K with the SAME permutation ----
        v_flat = v.reshape(b, c, hw)
        v_sorted, idx = self._stable_sort_fp32(v_flat, dim=-1)
        v_sorted = v_sorted.to(x.dtype)

        def take(t):
            return torch.gather(t.reshape(b, c, hw), -1, idx)

        q1, k1, q2, k2 = take(q1), take(k1), take(q2), take(k2)

        nh, hd = self.num_heads, c // self.num_heads
        rs = lambda t: t.reshape(b, nh, hd, hw)

        # BHR: B bins of HW/B elements each   -> long-range / global
        a_b = self._bin_attend(rs(q1), rs(k1), rs(v_sorted), B, hw // B)
        # FHR: HW/B bins of B elements each   -> fine-grained / local
        a_f = self._bin_attend(rs(q2), rs(k2), rs(v_sorted), hw // B, B)
        out = (a_b * a_f).reshape(b, c, hw)

        # ---- UNSORT: scatter back to original spatial positions ----------
        # Easy to omit; the network still trains, just worse, with no error.
        # scatter_ with the same idx is the exact inverse of the gather above.
        restored = torch.empty_like(out)
        restored.scatter_(-1, idx, out)
        return self.project_out(restored.reshape(b, c, h, w))


class DGFF(nn.Module):
    """Dual-scale Gated Feed-Forward.

    1x1 expand -> pixel-shuffle -> [5x5 dw || 3x3 dilated dw] -> Mish gate ->
    unshuffle -> 1x1 project.

    The pixel-shuffle is what makes this CHEAP, not expensive: it trades a 4x
    channel reduction for 4x the spatial extent, so the depthwise convolutions
    run on dim*r/8 channels instead of dim*r.  Parameters are 1.5 * h * dim.
    """

    def __init__(self, dim: int, expansion: float = 8.0 / 3.0, bias: bool = True):
        super().__init__()
        h = _round8(dim * expansion)
        assert h % 8 == 0, h
        self.h = h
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


class HistogramTransformerBlock(nn.Module):
    """F <- F + DHSA(LN(F));  F <- F + DGFF(LN(F))."""

    def __init__(self, dim: int, num_heads: int, bins: int = 8,
                 expansion: float = 8.0 / 3.0, bias: bool = True):
        super().__init__()
        self.norm1, self.norm2 = LayerNorm2d(dim), LayerNorm2d(dim)
        self.attn = DHSA(dim, num_heads, bins, bias)
        self.ffn = DGFF(dim, expansion, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))
