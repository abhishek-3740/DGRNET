# DGRNet — Implementation Plan

**Implements:** [`ARCHITECTURE_SPEC.md`](./ARCHITECTURE_SPEC.md) v1.0
**Unfamiliar notation?** Every acronym in this file (DHSA, DGFF, SFT, BHR/FHR,
EMA, HTB, LPIPS, …) is defined in plain English in
[`ARCHITECTURE_SPEC.md` §0.0 Glossary](./ARCHITECTURE_SPEC.md#00-glossary--every-acronym-in-this-document-in-plain-english).
**Author of record:** this plan is written for me (Claude) to execute; it is self-contained and states its own verification.
**Date:** 13 August 2026

---

## 0. Preflight — measured, not assumed

Everything in this section was executed against the actual environment before the plan was written.

### 0.1 Environment

```
python 3.12.7 · torch 2.9.1+cpu · torchvision 0.24.1+cpu · CUDA: False · threads: 4
OK:   numpy 1.26.4, cv2 4.10.0, yaml 6.0.2, tqdm 4.67.3, einops 0.8.2,
      lpips, timm 1.0.27, scipy 1.13.1, PIL 12.3.0
MISS: pytorch_msssim
torch.fft: available · torch.utils.checkpoint: available
```

**Consequences that shape this plan:**

| Finding | Consequence |
|---|---|
| **No CUDA, 4 CPU threads** | Every build step must be verifiable at ≤128 px on CPU. Training is Phase B and is *blocked on hardware*, not on code. |
| `pytorch_msssim` missing | Add to `requirements.txt`, or implement MS-SSIM in `losses/terms.py` (~40 lines). **Decision: implement it** — one fewer dependency, and `basicsr/metrics/psnr_ssim.py` already carries a Gaussian-kernel SSIM to crib the windowing from. |
| `lpips` present | Use it for the training loss. For *evaluation* use the challenge protocol exactly: AlexNet backbone, pixels normalized to [−1, 1]. |
| `einops` present | Use for DHSA's bin reshaping — the sort/gather index gymnastics are where bugs hide. |
| **`data/` does not exist** | The Raindrop Clarity dataset is not on this machine. All dataloader work must be verifiable against **synthetic fixtures**. |

### 0.2 Reuse inventory — what already exists and is verified working

| Asset | Status | Use |
|---|---|---|
| `stage2_Refiner/models/nafnet_refiner.py` | ✅ verified (instantiated, 67.89 M @ width-64) | `NAFBlock`, `LayerNorm2d`, `SimpleGate` → decoder, **import, do not rewrite** |
| `stage2_Refiner/losses/charbonnier.py` | ✅ `CharbonnierLoss` | φ₁ pixel term |
| `stage2_Refiner/losses/edge_loss.py` | ✅ Sobel + RGB→luma | **Structure** reusable; swap Sobel → LoG |
| `stage2_Refiner/utils/misc.py` | ✅ `set_seed`, `ensure_dir`, `save_checkpoint`, `load_checkpoint`, `clamp_image` | training harness |
| `stage2_Refiner/utils/psnr.py` | ✅ `psnr()` | quick training-loop metric only |
| `basicsr/metrics/psnr_ssim.py` | ✅ `calculate_psnr`, `calculate_ssim` | official-protocol eval (Y channel) |
| `inference.py` / `scripts/generate_TTA.py` | ✅ working 8-fold TTA | port the transform/inverse logic into `infer/ensemble.py` |
| `configs/*.py` | ✅ YAML→module injection pattern | keep the pattern |
| **`stage2_Refiner/datasets/`** | ❌ **absent** — imported by `train_stage2.py`, never committed | irrelevant to DGRNet; note it so nobody wastes time looking |

### 0.3 Parameter budget — re-derived, two spec errors found and fixed

Ran an analytic count with real `nn.Module`s for every small component and an HTB constant calibrated against Histoformer's published 11.69 M at this exact config (C=36, blocks [4,4,6,8]) → **k ≈ 12.02 C²/block**.

| Component | Spec claimed | **Measured** | Verdict |
|---|---|---|---|
| Encoder + latent HTB | ~7.2 M | **9.783 M** | under-estimated |
| Decoder NAFBlock | ~2.8 M | **1.052 M** | over-estimated |
| Grounding Φ_M | 0.47 M | **0.154 M** | 3× over-estimated (harmless) |
| SFT conditioning | 0.05 M | **2.482 M** | 🔴 **50× under-estimated — design flaw** |
| Gate | 0.02 M | **334** | fine |
| **Total** | 10.5 M | **13.71 M** | over budget |

**The SFT finding is a genuine design flaw, not a bookkeeping slip.** A 3×3 convolution from `C` to `2C` costs `18C²` parameters, not `2C²`. At the latent level (C = 288) that is **1.49 M in a single layer** — larger than the entire grounding U-Net, for a conditioning mechanism.

**Fix applied to the spec:** tap Φ_M's existing multi-scale decoder features as a shared conditioning trunk; each injection point becomes a single `Conv1×1`. **2.482 M → 0.064 M**, and the trunk is already nonlinear so the single head is non-degenerate.

**Corrected total: 11.29 M.** Still under the 12 M working ceiling, still ~2.3× smaller than the 26.1 M Restormer it replaces.

---

## 1. Repository layout

New code lives under `dgrnet/`, isolated from the existing NTIRE pipeline. Nothing outside `dgrnet/` is modified except `requirements.txt`.

```
dgrnet/
├── models/
│   ├── blocks/
│   │   ├── htb.py           # DHSA (dyn-range conv, BHR/FHR) + DGFF + HistogramTransformerBlock
│   │   ├── sft.py           # SFT injection head (1×1 from Φ_M trunk)
│   │   └── gate.py          # AdaptiveGate — SINGLE conv, zero-W / bias +0.4055
│   ├── grounding.py         # Φ_M: ½-res U-Net + pixel-shuffle + full-res refine; exposes trunk feats
│   └── dgrnet.py            # assembly; returns dict(out, aux_x0, mask, gate)
├── data/
│   ├── raindrop_clarity.py  # triplet/pair dataset, cached mask normalizer, category label
│   ├── transforms.py        # flips, 90° rotations, paired crop. NO photometric jitter.
│   └── fixtures.py          # synthetic scenes for CPU testing (no real data required)
├── losses/
│   ├── terms.py             # charbonnier, LoG, fft, ms_ssim, pearson, soft_dice
│   └── composite.py         # DGRLoss: weights + perceptual ramp λ_p(t)
├── train/
│   ├── engine.py            # loop: accumulation, EMA, grad-checkpoint, curriculum, AMP
│   ├── stage0_grounding.py
│   ├── stage1_pretrain.py
│   └── stage2_finetune.py
├── infer/
│   ├── ensemble.py          # 8-fold geometric × multi-scale {1.0, 0.8, 1.2}, median reduce
│   └── stage3_scene.py      # scene grouping, median pseudo-GT, soft variance guard, TTA fine-tune
├── eval/
│   └── metrics.py           # PSNR-Y, SSIM-Y, LPIPS(Alex, [−1,1]), Score = PSNR + 10·SSIM − 5·LPIPS
├── configs/
│   └── dgrnet_base.yaml
└── tools/
    ├── count_params.py      # §0.3 budget table, re-runnable
    ├── profile_mem.py       # peak VRAM per curriculum phase (GPU only)
    └── safety_checks.py     # spec §8 checklist as executable asserts
tests/
└── test_dgrnet.py           # V1–V11 below
```

---

## 2. Build order

Strictly sequential. Each step ends with a runnable check; **do not start step N+1 while step N's check fails.**

### Phase A — buildable and fully verifiable on this machine (CPU)

| # | Deliverable | Check | Est. |
|---|---|---|---|
| **A1** | `losses/terms.py` — charbonnier, LoG, fft, ms_ssim, pearson, soft_dice | **V6** magnitudes; LoG on a noise-only tensor ≪ LoG on an edge tensor | 1 h |
| **A2** | `data/fixtures.py` — synthetic scenes: static background + moving elliptical "drops" + defocus variant + sensor noise, emitting `(x̃, x₀, b₀, category, scene_id)` | fixture triplets satisfy `x₀ = b₀` for bg-focused and `x₀ ≠ b₀` for rd-focused | 1.5 h |
| **A3** | `data/raindrop_clarity.py` + `transforms.py` — real dataset, **cached full-image normalizer `S = max(max(raw), 0.05)`** | **V5** floor engages on a drop-free crop; mask histogram bimodal | 2 h |
| **A4** | `models/grounding.py` — Φ_M, exposing `{P_full, P_half, P_quarter, P_eighth}` trunk features | **V1** shapes; **V2** params = 0.154 M | 1.5 h |
| **A5** | `models/blocks/htb.py` — DHSA + DGFF. **Highest-risk file in the project.** | **V1** shapes at odd sizes; sort→attend→unsort round-trips to identity when attention is set to identity | 4 h |
| **A6** | `models/blocks/sft.py`, `gate.py` | **V3** `G = 0.600 ± 1e-4` at init; **V2** gate = 334 params | 0.5 h |
| **A7** | `models/dgrnet.py` — full assembly, NAFBlock decoder imported from `stage2_Refiner` | **V1, V2** total ≈ 11.29 M; **V4** gradient reaches every parameter | 2 h |
| **A8** | `losses/composite.py` — DGRLoss with λ_p(t) ramp | ramp is 0 before 30 k, 1 after 50 k; per-term logging present | 1 h |
| **A9** | `train/engine.py` — accumulation, EMA-on-optimizer-step, checkpointing, curriculum, AMP | **V8** determinism; **V9** checkpoint equivalence; **V7 single-batch overfit** | 3 h |
| **A10** | `eval/metrics.py` | reproduces `Score = PSNR + 10·SSIM − 5·LPIPS` against three published leaderboard rows | 1 h |
| **A11** | `infer/ensemble.py` | **V10** 8-fold TTA on an identity model returns the input exactly | 1.5 h |
| **A12** | `infer/stage3_scene.py` | **V11** on a synthetic scene: static background recovered, moving object not ghosted | 2 h |
| **A13** | `tools/count_params.py`, `tools/safety_checks.py`, `configs/dgrnet_base.yaml` | safety checklist passes end-to-end | 1.5 h |

**Phase A total ≈ 23 h of build. Requires no GPU and no dataset.** At the end, the model is proven correct — only its *accuracy* is unknown.

### Phase B — blocked on hardware

| # | Deliverable | Gate | Est. |
|---|---|---|---|
| B1 | `tools/profile_mem.py` on the real GPU; pin micro-batch per curriculum phase | headroom at phase 1c (256 px) | 2 h |
| B2 | Stage 0 grounding warm-up, 10 k it. | **mask IoU ≥ 0.55** | 2 h |
| B3 | SFT placement sweep — `enc` / `dec` / `both`, 20 k it. @128 px each | pick winner; ≥ +0.10 dB or drop SFT | 6 h |
| B4 | Ablation steps 4–6 (gate, aux head, full loss) | each ≥ its threshold in spec §4 | 12 h |
| B5 | **Stage 1**, 200 k, curriculum 128/192/256 | **Gate 1: ≥ 26.5 dB EMA, no TTA** | ~4 d |
| B6 | **Stage 2**, 100 k @ 384 (or 448 on A100) | **Gate 2: ≥ 27.3 dB, LPIPS ≤ 0.30** | ~4 d |
| B7 | Stage 3 scene adaptation | ≥ +0.8 score | 12 h |
| B8 | *Optional* latent Mamba | **≥ +0.15 dB or delete** | 1 d |

---

## 3. Verification ladder

`tests/test_dgrnet.py`. Every one runs on CPU in under a minute except V7.

| ID | Test | Passes when |
|---|---|---|
| **V1** | Forward at 64, 128, 192, and **non-multiples of 8** (129×193) | output shape == input shape; no crash. Catches pad/crop and pixel-shuffle bugs. |
| **V2** | `count_params.py` vs budget | `9 M ≤ total ≤ 11.29 M`. **A ceiling, not a band** — the old ±5 % form failed the model when V17 deleted 853,488 duplicated params (10.986 → 10.133 M) |
| **V3** | Gate at init | `G.mean() == 0.600 ± 1e-4`, `G.std() < 1e-6` (uniform) |
| **V4** | One backward **on the A2 fixtures — never on zeros, never on bare `randn`** | every parameter has `grad is not None`, `grad.abs().sum() > 0`, **and `grad.isfinite().all()`**. Catches dead branches, detached tensors, unused heads. |
| **V5** | Mask normalizer on a drop-free crop | `S` clamps to 0.05; `m̃.max() < 0.1`. **Catches the noise-amplification failure that has no loss-curve signature.** |
| **V6** | Loss terms on fixtures | all terms finite; after weighting, within 2 orders of magnitude of each other; `L_log(day) / L_log(night)` within 2× |
| **V7** | **Single-batch overfit** — 200 steps, one 64 px batch, LR 1e-3, **AMP force-disabled (fp32 only)** | **PSNR > 40 dB, loss → ~0.** The single most informative test in the suite: if the model cannot memorize one batch, no amount of GPU time will save it. fp32 is forced so a precision artefact can never be mistaken for a structural flaw — AMP stability is tested separately at B1. |
| **V8** | Determinism | same seed → identical loss to 1e-6 across two runs |
| **V9** | Grad-checkpoint equivalence | loss and grad-norm identical (≤1e-4) with checkpointing on vs off |
| **V10** | TTA involution | 8-fold ensemble wrapping an identity model returns the input to ≤1e-6. Catches inverse-transform ordering bugs — the classic silent TTA failure. |
| **V11** | Scene fusion | on a synthetic scene (static bg + one moving object + per-frame drops): background PSNR improves vs single-frame; moving object shows **no ghosting**; blend weight map is smooth (no hard seams) |
| **V12** | **Sort determinism** — same input, 20 forward passes, fp32 and bf16 | the DHSA permutation index `d` is **bit-identical every time**. Fails if `stable=True` was forgotten or the sort leaked into autocast. This is the detector for the failure mode V9 can only catch indirectly. |
| **V13** | **SFT spatial alignment** — forward at 129×193 and 512×512 | every `(γ_l, β_l)` matches its `F_l` **exactly** in H and W with no interpolation anywhere in the path; `assert γ.shape[-2:] == F.shape[-2:]` |
| **V14** | **Divisibility** — forward at 5 sizes after padding to 32 | `HW % num_heads == 0` at all four levels; no sequence padding is ever constructed. Measured: at pad=8, factors 2/4/8 **all** fail (129×193 → 17×25 at level 3, HW=425) |
| **V15** | Every output produced at padded resolution, then unpadded | `aux_x0` at 720×480 is not resized straight to `(H, W)` — a shape-only test cannot see this |
| **V16** | `norm: layer\|instance` + the validation pass | `instance` is invariant to **per-channel** affine change (`layer` is not); `layer` is invariant to a uniform offset too, so a uniform-offset test proves nothing. Score == `PSNR + 10·SSIM − 5·LPIPS`, runs on the EMA shadow, `batch_size == 1` enforced, train/eval state restored, train/val scene-disjoint |
| **V17** | **Equivalence vs the upstream repos** — weight-copy + tensor diff against `sunshangquan/Histoformer` and `megvii-research/NAFNet` | `NAFBlock`, `LayerNorm2d`, `DGFF` and `DHSA` all reproduce upstream to float noise; deliberate divergences (`stable=True`, no input mutation, shifted `softmax_1`, affine norm, half-width DGFF) each asserted explicitly. **Skips cleanly if the clones are absent.** |

**Gate to Phase B: V1–V11 all green.** Burning ~$300 of GPU rental on unverified code is the failure mode this ladder exists to prevent.

> **V17 exists because V1–V15 could not have caught what it caught.** Every one of
> them is structural — shapes, finiteness, divisibility, dtype, determinism — and a
> block that is *wrong but self-consistent* passes all of them. The ladder was
> 12/12 green while DHSA carried a duplicated conv pair, never undid its spatial
> sort, used a bin mechanism upstream does not have, and used the wrong softmax.
> **A green ladder means the code is self-consistent. Only V17 means it is right.**

---

## 4. Implementation notes for the risky parts

### 4.1 `htb.py` — DHSA (allow 4 h; this is where the project will actually get stuck)

> **V17 (14 Aug 2026): the order of operations below was paraphrased from the
> paper, and three of its five steps were wrong. It is superseded by
> `dgrnet/models/blocks/htb.py::DHSA`, which is verified numerically identical to
> `sunshangquan/Histoformer` (`max|Δ| ≤ 1.8e-07` at dim 36/144/288). Kept here
> only as a record of what a plausible-sounding paraphrase cost.**
>
> | # | What this plan said | What upstream does |
> |---|---|---|
> | 1 | a dynamic-range conv **then** a separate qkv conv | the sort feeds `qkv`/`qkv_dwconv` **directly** — there is no second conv pair. Building both cost 853,488 params |
> | 3 | BHR = `B` bins of `HW/B`; FHR = `HW/B` bins of `B` | both fold `factor` into the **channel** axis: one `(head_dim·factor)²` attention per head, not one per bin. `factor` **is** `num_heads` — there is no `B` |
> | 4 | `softmax(QKᵀ/√k)` | `softmax_1` = `exp(x)/(Σexp(x)+1)`, and scaling is a learnable `temperature`, not `1/√k` |
> | 5 | unsort ✅ | correct — but there are **two** sorts to undo, and the plan only names one. The spatial sort from step 1 must also be reversed at the very end |

Order of operations, **as verified against the upstream source**:
1. **Spatial sort:** sort the first half of the channels along `-2`, then `-1`; keep both index tensors. No convolution here.
2. `qkv` (1×1) → `qkv_dwconv` (3×3 depthwise) → `chunk(5)` = `Q₁,K₁,Q₂,K₂,V`.
3. **Sort V by intensity and gather Q/K by V's index:** `V, d = Sort(reshape(V))`; `Q₁,K₁,Q₂,K₂ = Gather(·, d)`.
4. **Two reshapings of the same sorted sequence:** BHR reads `HW` as `(factor, hw)` (strided → global); FHR as `(hw, factor)` (contiguous → local). Both → `b head (c·factor) hw`.
5. `A = A_B ⊙ A_F` with `softmax_1` and a learnable `temperature`; unsort `d`; `project_out`; **then undo the step-1 spatial sort.**

Pitfalls, each of which produces plausible-looking output:
- `d` must be **int64** and the unsort must use `scatter` with the *same* index — a `Gather`/`Gather` pair silently permutes the image.
- Sorting is on **V's** magnitude, not Q's or K's.
- **Both** unsorts are easy to omit and the network still trains — to a worse optimum, with no error. Omitting the *spatial* one leaves the attention output misaligned with the residual it is added to. This is exactly what happened, and only V17 found it.

**Three hard requirements, each measured:**

**(i) Make divisibility structural — do not pad the sequence.**
`HW` must be divisible by `factor` (== `num_heads`) at *every* level. Re-measured at V17 over the V12 test sizes:
```
input padded to multiple of  8 → factor 1 OK; factors 2, 4, 8 ALL fail
                                 (129×193 → 136×200 → 17×25 at level 3, HW = 425)
input padded to multiple of 32 → factors 1, 2, 4, 8 all OK at all four levels
```
So **pad the input to a multiple of 32** (not 8). `assert HW % factor == 0` at every level so a future config change fails loudly.

> The conclusion is unchanged; two things around it were wrong. There is no `B ∈ {4, 8, 16}` to constrain — the knob does not exist. And the earlier note that padding "drags in the `softmax([-inf, …]) = NaN` path" describes a **masking** approach upstream does not use: it zero-pads the sequence and lets `softmax_1` absorb it, which is finite on an all-zero row. The `-inf` fallback below is therefore hypothetical, not a thing upstream ever needs.

*Fallback only if a factor larger than the padding multiple is ever required:* build a boolean `is_pad`, set those attention scores to `-inf` before the softmax — **and guard bins that are entirely padding**, because `softmax([-inf, …]) = NaN` (verified). Prefer upstream's zero-pad + `softmax_1`, which has no such failure mode.

**(ii) `torch.sort(..., stable=True)`, always.** The default is `stable=False`, leaving tie order unspecified. Gradient checkpointing recomputes the forward during backward; an unstable sort can return a *different* permutation on recompute, so gradients get computed against a different ordering than the forward used. Silently wrong, and **V9 is the only test that would catch it.**

**(iii) Compute the sort in fp32 even under AMP** — wrap the dynamic-range conv and sort in `torch.autocast(enabled=False)`. Measured on a realistic 36×64×64 feature map:

| dtype | unique values / 147,456 | tied elements |
|---|---|---|
| fp32 | 146,830 | 626 |
| **bf16** | **1,354** | **146,102 (99.1 %)** |

bf16 collapses the feature map into ~1.3 k distinct levels. This does not merely destabilise the ordering — it **destroys the mechanism**, because DHSA's entire premise is that bins correspond to intensity structure. Everything downstream of the sort may stay in bf16; the sort itself may not.

*Build this with attention forced to identity first, assert the sort→unsort round-trip is exact, then enable attention.*

### 4.2 `sft.py` — spatial alignment is an assertion, never an interpolation

Φ_M's body runs at ½ resolution, so its features live at H/2, H/4, H/8, plus the full-res feature from its pixel-shuffle refine head. These map one-to-one onto the backbone's four levels:

| Backbone level | Resolution | Φ_M source | Channels |
|---|---|---|---|
| 1 | H | refine-head feature (post pixel-shuffle) | 16 |
| 2 | H/2 | Φ_M decoder L1 output | 16 |
| 3 | H/4 | Φ_M decoder L2 output | 32 |
| Latent | H/8 | Φ_M encoder L3 output | 64 |

The mapping is exact by construction — but only while the input is padded to a multiple of 32, which §4.1(i) already requires for a different reason.

**`assert γ.shape[-2:] == F_l.shape[-2:]` at every injection point, and never call `F.interpolate` in this path.** A mismatch raises a broadcast error, which is the *good* outcome; the dangerous repair is someone silencing it with an interpolate, which blurs the conditioning signal and produces no error at all. If shapes disagree, the input padding is wrong — fix that, not the symptom (**V13**).

### 4.3 `stage3_scene.py` — scene grouping

Scene identity must come from the dataset's directory/filename structure, **not** from image similarity. Verify the grouping against the real data before trusting Stage 3, and log frames-per-scene: a scene of size 1 must fall through to the per-frame prediction, not crash the median.

### 4.4 EMA and accumulation

`ema.update()` goes in the `if (step + 1) % accum == 0:` branch, next to `optimizer.step()`. Calling it per micro-batch makes the effective decay `0.999^accum` — a silent, invisible change to the schedule (spec §8, check 8).

---

## 5. Self-verification of this plan

What I actually ran while writing it, and what it changed.

| Claim | How verified | Result |
|---|---|---|
| Environment supports the design | imported every dependency, probed `torch.fft` / `checkpoint` / CUDA | ✅ — `pytorch_msssim` missing → plan writes its own MS-SSIM |
| `nafnet_refiner.py` is reusable | instantiated earlier this session (67.89 M @ width-64) | ✅ import, don't rewrite |
| `stage2_Refiner/datasets/` is missing | `ls` | ✅ confirmed absent — noted so it isn't hunted for |
| Reused helper APIs exist | grepped `def`/`class` in `misc.py`, `psnr.py`, `charbonnier.py`, `basicsr/metrics/psnr_ssim.py` | ✅ all present as assumed |
| Parameter budget is ~10.5 M | analytic count, real modules + HTB constant calibrated on Histoformer's 11.69 M | ❌ **13.71 M** — found the 2.48 M SFT flaw |
| SFT fix restores the budget | recomputed with shared-trunk 1×1 heads | ✅ 2.482 M → 0.064 M; **total 11.29 M**; spec patched |
| No GPU on this machine | `torch.cuda.is_available()` | ✅ False → Phase A/B split |

**Two spec defects found and fixed before any code was written:** the SFT parameter blow-up (§1.4) and the wrong component composition in the budget table (§1.8). The earlier total was coincidentally near-correct while three of its five line items were wrong — which is exactly why spec §8 check 10 says to print the real count.

### Known-weak points in this plan

1. **The HTB constant (12.02 C²/block) is calibrated, not measured from source.** It reproduces Histoformer's published total under an assumed decoder mirroring of [6,4,4]. If the real decoder differs, encoder/decoder split shifts — total stays right, composition may not. **Resolved at A5 by printing the real count.**
2. **FLOPs are still unmeasured.** No `fvcore`/`thop` installed and no GPU. The ~13–14 GFLOPs figure is unverified — add a measurement at B1.
3. **Fixtures are not the real distribution.** V1–V11 prove correctness, never accuracy. Nighttime glare, defocus statistics, and drop morphology cannot be synthesized faithfully. **A green ladder means the code is right, not that the model is good.**
4. **Gate 1 (26.5 dB) is inferred, not derived.** It sits between our 25.82 and the field's 26.5–28.3. If Stage 1 lands at 26.2, the call is genuinely ambiguous — decide the tolerance *before* seeing the number.
5. **Stage 3 depends on scene grouping that has never been inspected**, because the dataset isn't here. If the released test set lacks scene structure, Stage 3 — the single highest-value stage — does not apply at all. **Verify this the day the data lands, before building anything on top of it.**

---

## 6. Immediate next action

**Start at A1 and work down.** Phase A needs no GPU and no dataset, so it can complete while hardware and data are being arranged, and it front-loads every failure that is cheap to fix.

Two things to confirm in parallel, both of which can invalidate parts of Phase B rather than Phase A:
- **GPU access and duration** — decides whether B5/B6 are 8 days or two months.
- **Whether the Raindrop Clarity release carries scene/sequence structure** — decides whether Stage 3 exists.
