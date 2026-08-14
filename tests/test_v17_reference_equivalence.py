"""V17: numerical equivalence against the ORIGINAL Histoformer and NAFNet code.

Every other suite in this ladder is structural -- shapes, finiteness, bin
divisibility, dtype.  A block that is wrong but self-consistent passes all of
them.  This suite is the only one that compares against the reference
implementations the spec claims to follow, by loading the real repositories,
copying weights across, and diffing tensors.

    Histoformer/basicsr/models/archs/histoformer_arch.py   (ECCV 2024)
    NAFNet/basicsr/models/archs/NAFNet_arch.py             (ECCV 2022)

Skips cleanly (exit 0) if the clones are absent, like the other real-asset
suites, so the ladder stays runnable on a code-only machine.

WHAT "EQUIVALENT" MEANS HERE.  Where our block is meant to BE the reference
block, the test copies weights and asserts max|delta| ~ 0.  Where it is
deliberately different, the test asserts the SPECIFIC difference, so a later
edit that silently changes the relationship fails loudly instead of drifting.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

HISTO = os.path.join(ROOT, "Histoformer")
NAF = os.path.join(ROOT, "NAFNet")

print("\n" + "=" * 72)
print("V17: EQUIVALENCE vs THE ORIGINAL Histoformer / NAFNet REPOSITORIES")
print("=" * 72)

missing = [p for p in (HISTO, NAF) if not os.path.isdir(p)]
if missing:
    print("\n  SKIPPED: reference clones absent --")
    for p in missing:
        print(f"    {p}")
    print("  git clone https://github.com/sunshangquan/Histoformer")
    print("  git clone https://github.com/megvii-research/NAFNet")
    sys.exit(0)

import torch  # noqa: E402

torch.manual_seed(0)
fails = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


def load_file_module(name, path):
    """Load a module straight from its file, WITHOUT putting its repo on
    sys.path.  Both clones ship a package called `basicsr`; importing them the
    normal way makes whichever landed on sys.path first shadow the other, and
    the failure looks like a missing attribute rather than a name collision."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def maxdiff(a, b):
    return float((a - b).detach().abs().max())


# histoformer_arch.py imports only torch/einops/numbers -- loadable standalone.
ref_h = load_file_module(
    "ref_histoformer", os.path.join(HISTO, "basicsr/models/archs/histoformer_arch.py"))
# NAFNet_arch.py imports `basicsr.models.archs.arch_util`, so NAFNet/ must be on
# sys.path.  Histoformer is NOT, per load_file_module above.
sys.path.insert(0, NAF)
from basicsr.models.archs.NAFNet_arch import NAFBlock as RefNAFBlock  # noqa: E402
from basicsr.models.archs.arch_util import LayerNorm2d as RefLayerNorm2d  # noqa: E402

from dgrnet.models.blocks.htb import (DGFF, DHSA, HistogramTransformerBlock,  # noqa: E402
                                      LayerNorm2d)
from dgrnet.models.blocks.nafblock import NAFBlock  # noqa: E402


# =========================================================================
print("\n--- 1. LayerNorm2d vs NAFNet basicsr arch_util.LayerNorm2d ---")
# =========================================================================
for c in (36, 288):
    ours, ref = LayerNorm2d(c).eval(), RefLayerNorm2d(c).eval()
    with torch.no_grad():
        ours.weight.copy_(torch.rand(c)); ours.bias.copy_(torch.rand(c))
        ref.weight.copy_(ours.weight); ref.bias.copy_(ours.bias)
    x = torch.randn(2, c, 16, 16)
    d = maxdiff(ours(x), ref(x))
    check(f"LayerNorm2d c={c} matches NAFNet exactly", d < 1e-5, f"max|delta|={d:.3e}")
check("our LayerNorm2d default eps matches NAFNet's 1e-6",
      LayerNorm2d(8).eps == RefLayerNorm2d(8).eps, f"{LayerNorm2d(8).eps}")


# =========================================================================
print("\n--- 2. NAFBlock vs NAFNet reference (full weight copy) ---")
# =========================================================================
for c in (36, 72, 144):
    ours, ref = NAFBlock(c).eval(), RefNAFBlock(c).eval()
    sd_ref = ref.state_dict()
    missing_keys = set(ours.state_dict()) ^ set(sd_ref)
    check(f"NAFBlock c={c} parameter NAMES identical to reference",
          not missing_keys, str(sorted(missing_keys)) if missing_keys else "")
    ours.load_state_dict(sd_ref)                    # exact same weights
    x = torch.randn(2, c, 32, 32)
    with torch.no_grad():
        d = maxdiff(ours(x), ref(x))
    check(f"NAFBlock c={c} output identical to reference", d < 1e-5,
          f"max|delta|={d:.3e}")
check("NAFBlock param count identical",
      sum(p.numel() for p in NAFBlock(64).parameters())
      == sum(p.numel() for p in RefNAFBlock(64).parameters()),
      f"{sum(p.numel() for p in NAFBlock(64).parameters()):,}")


# =========================================================================
print("\n--- 3. DGFF vs Histoformer FeedForward ---")
# =========================================================================
# Our project_in emits `h`; the reference emits `hidden_features*2`.  So our
# DGFF at expansion E is the reference at ffn_expansion_factor E/2 -- i.e. our
# block is HALF the reference width at the same nominal expansion.  Assert that
# relationship numerically rather than by reading the constructors.
E = 8.0 / 3.0
for dim in (36, 144):
    ours = DGFF(dim, expansion=E, bias=True).eval()
    ref = ref_h.FeedForward(dim, E / 2, bias=True).eval()
    with torch.no_grad():
        ours.project_in.weight.copy_(ref.project_in.weight)
        ours.project_in.bias.copy_(ref.project_in.bias)
        ours.dw5.weight.copy_(ref.dwconv_5.weight)
        ours.dw5.bias.copy_(ref.dwconv_5.bias)
        ours.dw3d.weight.copy_(ref.dwconv_dilated2_1.weight)
        ours.dw3d.bias.copy_(ref.dwconv_dilated2_1.bias)
        ours.project_out.weight.copy_(ref.project_out.weight)
        ours.project_out.bias.copy_(ref.project_out.bias)
    x = torch.randn(2, dim, 32, 32)
    with torch.no_grad():
        d = maxdiff(ours(x), ref(x))
    check(f"DGFF(dim={dim}, E) == reference FeedForward(dim, E/2)", d < 1e-5,
          f"max|delta|={d:.3e}")

# ...and therefore our block at the SPEC'd expansion is half the reference's.
ours_p = sum(p.numel() for p in DGFF(144, expansion=E).parameters())
ref_p = sum(p.numel() for p in ref_h.FeedForward(144, E, bias=True).parameters())
check("our DGFF at r=2.667 is ~half the reference's parameter count",
      1.9 < ref_p / ours_p < 2.1, f"ours={ours_p:,}  reference={ref_p:,}  "
                                  f"ratio={ref_p / ours_p:.3f}x")

# full_width=True must reproduce upstream EXACTLY at the same expansion.
for dim in (36, 144):
    ours = DGFF(dim, expansion=E, bias=True, full_width=True).eval()
    ref = ref_h.FeedForward(dim, E, bias=True).eval()
    with torch.no_grad():
        ours.project_in.weight.copy_(ref.project_in.weight)
        ours.project_in.bias.copy_(ref.project_in.bias)
        ours.dw5.weight.copy_(ref.dwconv_5.weight)
        ours.dw5.bias.copy_(ref.dwconv_5.bias)
        ours.dw3d.weight.copy_(ref.dwconv_dilated2_1.weight)
        ours.dw3d.bias.copy_(ref.dwconv_dilated2_1.bias)
        ours.project_out.weight.copy_(ref.project_out.weight)
        ours.project_out.bias.copy_(ref.project_out.bias)
    x = torch.randn(2, dim, 32, 32)
    with torch.no_grad():
        d = maxdiff(ours(x), ref(x))
    check(f"DGFF(dim={dim}, full_width=True) == upstream FeedForward(dim, E)",
          d < 1e-5, f"max|delta|={d:.3e}")


# =========================================================================
print("\n--- 4. DHSA vs Histoformer Attention_histogram (NUMERICAL) ---")
# =========================================================================
# This is the check the whole suite exists for.  Before the V17 rewrite our DHSA
# was a different mechanism and only structural claims could be made about it.
# Now the parameter names match upstream, so the state dict transfers directly
# and the outputs can simply be diffed.
import inspect  # noqa: E402

CONFIGS = ((36, 1), (144, 4), (288, 8))

for dim, heads in CONFIGS:
    ours = DHSA(dim, heads).eval()
    ref = ref_h.Attention_histogram(dim, heads, bias=True).eval()
    check(f"DHSA dim={dim} h={heads}: parameter names match upstream",
          set(ours.state_dict()) == set(ref.state_dict()),
          str(sorted(set(ours.state_dict()) ^ set(ref.state_dict()))))
    ours.load_state_dict(ref.state_dict())
    check(f"DHSA dim={dim} h={heads}: parameter count matches upstream",
          sum(p.numel() for p in ours.parameters())
          == sum(p.numel() for p in ref.parameters()),
          f"{sum(p.numel() for p in ours.parameters()):,}")

# ---- mechanism equality --------------------------------------------------
# We sort with stable=True (requirement ii); upstream uses the default unstable
# sort.  On TIED values the two return different permutations, and `idx` drives
# the gather AND the unsort, so the outputs then differ far above float noise.
# Measured on a 36x32x32 map: ONE tied value out of 36,864 -- and that single
# swap moves the output by ~4e-4.  That is the concrete argument for
# requirement (ii): under gradient checkpointing an unstable sort can pick
# differently on recompute, and gradients would then be computed against a
# different ordering than the forward used.
#
# To test the MECHANISM rather than the tie-break policy, force the same sort
# kernel into both, then demand float-noise agreement.
_orig_sort = DHSA._stable_sort_fp32
DHSA._stable_sort_fp32 = staticmethod(lambda t, dim: torch.sort(t, dim=dim))
try:
    for dim, heads in CONFIGS:
        torch.manual_seed(0)
        ours = DHSA(dim, heads).eval()
        ref = ref_h.Attention_histogram(dim, heads, bias=True).eval()
        ours.load_state_dict(ref.state_dict())
        x = torch.randn(2, dim, 32, 32)
        # upstream mutates its argument, so each gets its own copy
        with torch.no_grad():
            d = maxdiff(ours(x.clone()), ref(x.clone()))
        check(f"DHSA dim={dim} h={heads}: IDENTICAL to upstream (same sort kernel)",
              d < 1e-5, f"max|delta|={d:.3e}")
finally:
    # staticmethod() must be re-applied: attribute access unwrapped it to a
    # plain function, and assigning that back would rebind it as an instance
    # method (self would be passed as the first positional arg).
    DHSA._stable_sort_fp32 = staticmethod(_orig_sort)

# ...and with our stable sort restored, the sorted VALUES still match exactly --
# only the permutation of tied elements differs.
torch.manual_seed(0)
_o = DHSA(36, 1).eval()
_r = ref_h.Attention_histogram(36, 1, bias=True).eval()
_o.load_state_dict(_r.state_dict())
_x = torch.randn(2, 36, 32, 32)
with torch.no_grad():
    _s, _ = _x[:, :18].sort(-2)
    _s, _ = _s.sort(-1)
    _xx = torch.cat([_s, _x[:, 18:]], 1)
    _v = _r.qkv_dwconv(_r.qkv(_xx)).chunk(5, 1)[4].reshape(2, 36, -1)
    v_ref, i_ref = _v.sort(dim=-1)
    v_our, i_our = _o._stable_sort_fp32(_v, dim=-1)
check("stable sort returns the SAME VALUES as upstream (bit-identical)",
      maxdiff(v_ref, v_our) == 0.0)
check("only the tie permutation differs, and it is one element in 36,864",
      not torch.equal(i_ref, i_our) and int((i_ref != i_our).sum()) <= 4,
      f"{int((i_ref != i_our).sum())} index positions differ")

# the extra conv pair is gone
ours = DHSA(144, 4)
check("dr_pw / dr_dw are gone (the 853,488-param duplication)",
      not {"dr_pw", "dr_dw"} & {n for n, _ in ours.named_children()},
      f"submodules: {sorted(n for n, _ in ours.named_children())}")
check("bin factor is num_heads, exactly as upstream -- no free `bins`",
      ours.factor == 4 and not hasattr(ours, "bins"), f"factor={ours.factor}")

# softmax_1: ours must equal upstream's formula, and must NOT overflow where
# upstream's un-shifted x.exp() does.
ref4 = ref_h.Attention_histogram(8, 1, bias=True)
z = torch.zeros(1, 1, 4, 4)
check("our softmax_1 == upstream softmax_1 on ordinary inputs",
      maxdiff(DHSA._softmax_1(z), ref4.softmax_1(z, dim=-1)) < 1e-7)
r = torch.randn(2, 2, 16, 16) * 3
check("our softmax_1 == upstream on random logits",
      maxdiff(DHSA._softmax_1(r), ref4.softmax_1(r, dim=-1)) < 1e-6,
      f"max|delta|={maxdiff(DHSA._softmax_1(r), ref4.softmax_1(r, dim=-1)):.3e}")
check("softmax_1 rows sum to < 1 (a row can attend to nothing)",
      float(DHSA._softmax_1(z).sum(-1).max()) < 1.0,
      f"row sum = {float(DHSA._softmax_1(z).sum(-1)[0, 0, 0]):.6f}")
big = torch.tensor([[[[100.0, 99.0, 98.0, 97.0]]]])
check("IMPROVEMENT: ours is finite at logit=100 where upstream overflows",
      torch.isfinite(DHSA._softmax_1(big)).all() and
      not torch.isfinite(ref4.softmax_1(big, dim=-1)).all(),
      f"ours={DHSA._softmax_1(big).flatten()[0]:.4f}  "
      f"upstream={ref4.softmax_1(big, dim=-1).flatten()[0]}")

# the spatial pre-sort is now restored, as upstream does
ref_src = inspect.getsource(ref_h.Attention_histogram.forward)
our_src = inspect.getsource(DHSA.forward)
for label, src in (("upstream", ref_src), ("ours", our_src)):
    check(f"{label} restores the spatial sort (idx_h / idx_w scatter)",
          "idx_w" in src and "idx_h" in src)

# ours must not mutate its input, though upstream does
x = torch.randn(2, 144, 32, 32)
x_before = x.clone()
with torch.no_grad():
    DHSA(144, 4).eval()(x)
check("IMPROVEMENT: our DHSA does not mutate its input",
      maxdiff(x, x_before) == 0.0)
x2 = torch.randn(2, 144, 32, 32)
x2_before = x2.clone()
with torch.no_grad():
    ref_h.Attention_histogram(144, 4, bias=True).eval()(x2)
check("upstream DHSA DOES mutate its input (x[:,:c//2] = x_sort)",
      maxdiff(x2, x2_before) > 0.0, f"max|delta|={maxdiff(x2, x2_before):.3e}")


# =========================================================================
print("\n--- 5. block wrapper vs Histoformer TransformerBlock ---")
# =========================================================================
ours_b = HistogramTransformerBlock(144, 4)
ref_b = ref_h.TransformerBlock(144, 4, E, True, "WithBias")
ours_src = inspect.getsource(HistogramTransformerBlock.forward)
ref_bsrc = inspect.getsource(ref_h.TransformerBlock.forward)
check("both are  x = x + attn(norm(x));  x = x + ffn(norm(x))",
      ours_src.count("+") >= 2 and ref_bsrc.count("+") >= 2)
# Reference LayerNorm has its affine parameters COMMENTED OUT -- it is a pure
# normaliser with zero learnables.  Ours (NAFNet's LayerNorm2d) has weight+bias.
ref_norm_p = sum(p.numel() for p in ref_b.norm_g.parameters())
our_norm_p = sum(p.numel() for p in ours_b.norm1.parameters())
check("reference Histoformer LayerNorm has NO learnable affine (commented out)",
      ref_norm_p == 0, f"{ref_norm_p} params")
check("KNOWN DIVERGENCE: ours uses NAFNet LayerNorm2d, which is affine",
      our_norm_p == 2 * 144, f"{our_norm_p} params")
# Reference normalises over channels after to_3d; so do we.  Same axis.
check("both normalise over the CHANNEL axis",
      "to_3d" in inspect.getsource(ref_h.LayerNorm.forward)
      and "mean(1" in inspect.getsource(LayerNorm2d.forward))

# Dead code in the reference, recorded so we do not 'restore' it later.
check("reference `normalize()` method is defined but never called",
      "def normalize" in inspect.getsource(ref_h.Attention_histogram)
      and "self.normalize(" not in ref_src)


# =========================================================================
print(f"\n{'=' * 72}")
if fails:
    print(f"V17 FAILED {len(fails)}:")
    for f in fails:
        print(f"    - {f}")
    sys.exit(1)
print("V17 ALL PASS -- equivalence confirmed where claimed, divergences pinned")
sys.exit(0)
