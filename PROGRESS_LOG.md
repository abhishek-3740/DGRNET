# DGRNet — Phase A Progress Log

**Status: PHASE A + PHASE B COMPLETE, CPU-VERIFIED ON REAL DATA, AND THE BLOCKS
ARE NOW VERIFIED AGAINST THE UPSTREAM Histoformer / NAFNet SOURCES.
13/13 suites, 0 failures — see [V17](#v17--verified-against-the-real-histoformer--nafnet-repos-14-august-2026).
Blocked only on GPU provisioning.**

> **Read V17 before trusting any earlier entry in this log.** The ladder was
> 12/12 green while DHSA carried 853,488 params of a module the reference does
> not have, never undid its spatial sort, used a bin mechanism upstream does not
> have, and used the wrong softmax. Every check below V17 is *structural* —
> shapes, finiteness, divisibility, dtype — and a block that is wrong but
> self-consistent passes all of them. **Param count is now 10,132,701, not
> 10,986,189, and the DHSA described in earlier entries no longer exists.**

**Unfamiliar notation?** Every acronym used anywhere in this project is defined in
plain English in
[`ARCHITECTURE_SPEC.md` §0.0 Glossary](./ARCHITECTURE_SPEC.md#00-glossary--every-acronym-in-this-document-in-plain-english).

Working dir: `C:\Users\rajak\Desktop\DGRNet` · 3,358 LOC across 30 modules + 8 test suites
Interpreter: **`C:\Users\rajak\anaconda3\python.exe`** — the `python` on PATH is the
WindowsApps stub and fails. Also set `PYTHONIOENCODING=utf-8`; the console is cp1252
and non-ASCII output raises `UnicodeEncodeError`.

Run everything: `python tests/run_all.py`

---

## Final verification

```
[PASS]  V6      losses                        [PASS]  V7/V8/V9    training engine
[PASS]  V5      mask + transforms             [PASS]  A10/V10     metrics + TTA
[PASS]  A5/V12/V14  histogram transformer     [PASS]  V11         scene fusion
[PASS]  A6/V3/V13   SFT + gate                [PASS]  spec §8     safety checklist (14/14)
[PASS]  V1/V2/V4    full model
```

**Model: 10,979,637 params (10.980 M), −2.7 % vs the 11.29 M budget.**
2.38× smaller than the 26.1 M Restormer it replaces; 14.7× smaller than the
161.9 M NTIRE 2026 pipeline.

| Component | Params |
|---|---|
| encoder HTB | 1,766,052 |
| latent HTB | 7,498,816 |
| decoder NAFBlock | 1,095,120 |
| grounding Φ_M | 156,961 |
| SFT (7 × 1×1) | 63,792 |
| gate | 334 |
| aux head | 1,947 |
| resample/fuse/io | 396,615 |

Headline results: **V7 overfit → 71.58 dB**; **V9 checkpoint delta exactly 0.00e+00**;
score formula reproduces all 5 published leaderboard rows to <1e-3.

---

## A1 — `losses/terms.py` ✅ (V6)

Charbonnier, LoG, FFT, MS-SSIM (written locally — `pytorch_msssim` absent), Pearson,
MaskLoss, soft_dice. **4 initial failures, 3 were wrong test assertions:**

1. `LoG ~0 on identity = 1e-3` — **test bug.** LoG wraps Charbonnier so it inherits the
   `sqrt(0+eps²)=eps` floor. Constant offset ⇒ zero gradient ⇒ harmless.
2. `dice(x,x)=0.667≠1` — **correct math.** For continuous targets
   `f(t,t)=2Σt²/2Σt=E[t²]/E[t]=0.667` for `t~U(0,1)`; verified analytically and
   numerically. Soft Dice biases toward confident masks, which is why the spec pairs it
   with BCE. Test now asserts `==1` on *binary* targets and self>mismatch on continuous
   (0.667 vs 0.494).
3. `LoG edge/noise=1.1×` — **test bug.** One boundary covers 1/64 of the image and is
   diluted by a whole-image mean. Switched to 4 px stripes every 8 px →
   **LoG 14.18× vs raw-Laplacian 3.95×, a 3.6× discriminability gain.**
4. `weighted terms span 242×` — **real, resolved deliberately.** Measured `norm="ortho"`
   (0.229/0.230/0.231 at 64/128/256 px) vs unnormalised (14.7/29.4/59.1). Unnormalised
   scales with N, so the 128→192→256 curriculum would **silently double the effective FFT
   weight between phases**. Kept ortho; if B4 shows under-contribution, **raise the weight,
   never the normalisation.**

## A2 — `data/fixtures.py` ✅

Four categories, correct triplet/pair structure (`x0==b0` iff background-focused),
stationary-camera scenes (identical background, drops move). Confirmed the hazard V5
guards: a drop-free crop has `raw.max()=0.028`, so `/(max+1e-6)` amplifies noise **36×**.
Fixed `torch.linspace(generator=)` — not a supported kwarg.

## A3 — `data/raindrop_clarity.py` + `transforms.py` ✅ (V5)

**MASK_FLOOR corrected 0.05 → 0.25, derived from measurement.** Over 40 crops of each kind:
drop-free `0.0254–0.0318`, with drops `0.4983–2.2972` — a clean 15.7× empty gap. The spec's
0.05 sits *inside* the noise band and maps worst-case noise to **0.64**, the exact
hallucination target it was meant to prevent. 0.25 maps it to 0.127 while leaving every
real drop untouched. Rule: floor = half the faintest genuine drop.
`tools/measure_mask_floor.py` re-derives it; **re-run on real data at B2.**

Also fixed: `F.pad(mode='reflect')` requires pad < dim, so padding a 16 px tensor to 32
raised. Added `safe_pad` with a replicate fallback.

## A4 — `models/grounding.py` ✅ (0.157 M)

½-res body → learned pixel-shuffle → full-res refine. All four trunk taps land exactly on
the backbone levels at every tested size. **GroupNorm, not BatchNorm** — Stage 2 runs at
micro-batch 1 where BatchNorm statistics come from a single sample.

## A5 — `models/blocks/htb.py` ✅ (V12, V14) — passed first run

The highest-risk file. All three hard requirements enforced and measured:
- **Divisibility structural:** `bins ∈ {4,8,16}` all work at pad-32; **no bin count works at
  pad-8** — confirming the spec fix. No sequence padding exists, so the
  `softmax([-inf,…])=NaN` path is unreachable.
- **`stable=True`:** permutation bit-identical across 20 forwards.
- **fp32 sort under autocast:** bf16 leaves **1,347 unique values out of 147,456 (99.1 %
  tied)** vs fp32's 146,826.
- `scatter_` inverts the sort with **exactly 0.00e+00** error.

## A6 — `blocks/sft.py` ✅ (V3, V13)

Gate initialises to **0.600000** (std 5.96e-08), bias `ln(0.6/0.4)=0.405465`, 334 params,
single conv. SFT is identity at init; trunk-head form is **40× cheaper** at the latent level
(1,496,448 → 37,440). Alignment asserted, no `interpolate` in the path.

## A7 — `models/dgrnet.py` ✅ (V1, V2, V4)

**V4 initially failed: 224 decoder params with zero gradient. Not a bug.** NAFBlock uses
ReZero-style init (`beta=gamma=0`), so `y = inp + x*beta` gives branch weights
`dL/dw ∝ beta = 0`. But `dL/dbeta = dL/dy·x` is non-zero (measured 1.59e-02), so beta moves
at step 1. Verified: **224 zero-grad at step 0 → 0 at step 1**, loss decreasing
0.836→0.680→0.624. V4 now asserts *no permanently dead parameter* after warm-up — the same
one-step-delay pattern as the gate's zero-init weights.

## A8/A9 — `losses/composite.py`, `train/engine.py` ✅ (V7, V8, V9)

- **V7 overfit: 27.98 → 71.58 dB** in 200 steps, AMP force-disabled.
- **V8:** identical losses to 1e-6 on the same seed.
- **V9:** loss and grad-norm delta **exactly 0.00e+00** with/without checkpointing — which
  is also the detector for an unstable sort.
- **EMA:** 4 micro-batches @ accum=4 → 1 optimizer step, 1 EMA update (spec §8 ck 8).
- Curriculum capped at **256 px**, never 384 (would OOM per IIRLab/NCHU evidence).

## A10–A13 — metrics, ensemble, Stage 3, tools ✅ (V10, V11)

- **Score formula** reproduces all 5 leaderboard rows to <1e-3.
- **V10:** all 8 D4 inverses exact; median TTA on identity returns input at 0.00e+00. A
  reversed inverse order *would* be caught.
- **V11:** median fusion recovers the static background to **120 dB** (exact); confidence
  guard cuts moving-object ghosting **0.0409 → 0.0260**; blend map max jump **0.244** vs
  **1.00** for a hard switch. Scenes of 1 frame fall through without crashing.
- **Safety checklist 14/14.** Check 6 initially failed at ratio 2.07 — made **directional**:
  the guarded failure is night ≫ day (noise amplification); measured night/day = **0.48×**,
  the benign direction. Verified LoG holds the noise-response ratio at 0.99× where a raw
  Laplacian would not.

---

## Phase A.1 — post-review fix pass

A full read-through of the codebase against both documents surfaced four real
defects and six inconsistencies. All ten are fixed below. **Model is now
10,986,189 params (10.986 M), −2.7 % vs the 11.29 M budget** (+6,552 for the
crude skips).

### The four defects

**1. Aux head was misaligned whenever the input was not a multiple of 32.**
`dgrnet.py` upsampled the level-2 aux map from *padded* H/2 straight to the
*unpadded* `(H, W)`, squeezing the reflect-padded margin into the frame — so
`L_aux` was supervised against an `x0` spatially offset from the prediction.
Invisible at 128/192/256 px (all multiples of 32, zero padding) and silently
wrong at 720×480, which pads to 736. **V1 could not catch it: the output shape
stays correct.** Now upsamples to the padded size and then `unpad`s, like every
other output. New test **V15** pins it — see below.

**2. Φ_M's LR/10 never existed.** Spec §3 requires the grounding branch to enter
joint training at LR/10 so the Stage-0 warm-start is refined rather than
overwritten. The code assigned `g["lr"]` on a single param group and let
`_set_lr()` overwrite it on the next optimizer step; the line meant to fix that,
`eng.opt.add_param_group`, was **an attribute reference, not a call** — a no-op.
Replaced with real param groups in `Engine._param_groups` (`backbone` /
`grounding`, each carrying an `lr_scale` that `_set_lr` multiplies through), so
the ratio holds for all 200 k steps instead of zero of them. Stage 1 sets 0.1;
Stage 0 and Stage 2 leave it at 1.0. Group sizes are printed at startup.

**3. Dataloader RNG was shared across workers.** `self.rng = random.Random(seed)`
is copied into every DataLoader worker, so all workers drew the identical crop
and flip sequence, repeating identically each epoch. Removed; `__getitem__` now
derives a per-call generator from `torch.initial_seed()`, which the DataLoader
sets per worker and re-derives per epoch. Latent today (`workers: 0`) and a
silent 4-day-run defect the moment B5 raises it.

**4. Stage 3 forwarded a whole scene in one call.** `local(frames)` with all N
frames of a scene OOMs immediately at 720×480. Now micro-batched with gradient
accumulation, each chunk's loss scaled by its exact share of the frames — the
same update, a fraction of the peak memory. `micro_batch` is plumbed through
`stage3()` and the config.

### Cleanup

**5. Mask-scale cache was dead weight.** `save_cache()` had no caller, so
`runs/mask_scales.json` was never written, and `S` was filled lazily from a
`raw_full` that `__getitem__` had just computed anyway — the cache saved nothing
and was discarded whole every time the curriculum rebuilt the dataset. Now
`precompute_scales()` runs at index time (spec §1.3's actual requirement), reads
only images missing from the JSON, and persists. One full pass on first run,
free thereafter.

**6. Stage 0 ran the entire backbone for nothing.** The backward was already
confined to Φ_M; the forward was not, so 22 HTBs + 14 NAFBlocks executed on all
10 k steps. Added `DGRNet.grounding_only`, a flag rather than a wrapper module so
the checkpoint stays a drop-in full-DGRNet state dict for Stage 1. `DGRLoss` now
tolerates a mask-only output, so there is still exactly one loss class.

**7. `MASK_FLOOR` had two values.** `fixtures.py` hardcoded `0.05` while the
loader used `0.25`, so every fixture target was normalised on a scale the real
pipeline never produces. Now defined once in `raindrop_clarity.py` and imported
by the fixtures. **Kept at 0.25, not lowered to 0.05** — see the note at the end
of this section.

**8. Crude skip-connection implemented** (spec §1.2, was missing entirely).
`CrudeSkip`: avgpool → pointwise → depthwise, injected at levels 2, 3 and latent
(level 1 already sees the input via `intro`). 6,552 params. The depthwise conv is
zero-initialised so the skip is an exact no-op at step 0 and opens within one
optimizer step — the same one-step-delay pattern as the gate and NAFBlock's
`beta`/`gamma`. Config flag `crude_skip: true`.

**9. Safety check 13 hardcoded `bins=8`** and would have kept "passing" a test it
no longer performed after a config change to `bins: 16`. Now read off the model.

**10. `use_checkpoint` YAML was silently overridden.** `EngineConfig` defaulted to
a hard `True` that clobbered whatever the model block said. Default is now
`None` = "respect the model's own setting", and the stage entry points read the
value from the YAML.

> **One deviation from the fix list, stated plainly.** The instruction was to
> standardise `MASK_FLOOR = 0.05`. I unified the constant to a single definition
> as asked, but held the **value at 0.25**: 0.05 is the value A3 already
> disproved by measurement (drop-free crops reach 0.0318, so 0.05 maps
> worst-case noise to 0.64 — the exact hallucination the floor exists to
> prevent), and it fails V5's `m_good.mean() < 0.05` assertion, which conflicts
> with the requirement that V1–V14 stay green. It is now a **one-line change** in
> `raindrop_clarity.py:MASK_FLOOR` if you want it anyway.

### New tests

**V15 — aux padding alignment.** A forward on `x` and a forward on
`pad_to_multiple(x)` construct the *same* padded tensor internally, so every
unpadded output must agree exactly. Measured at 129×193 and 97×65 (both pad by
31 px) plus 160×224 as a zero-padding control: **`max|Δ| = 0.00e+00` on
`aux_x0`**, with `out` as a control. The pre-fix code diverged here while its
*shape* stayed correct, which is precisely why V1 could not see it.

**Stage-0 / param-group checks** (in the engine suite): `grounding_only` returns
`{'mask'}` alone; `DGRLoss` accepts a mask-only output; gradient reaches **58
grounding tensors with all 798 backbone tensors untouched**; the optimizer has
`['backbone', 'grounding']` groups; Φ_M starts at LR/10 **and the ratio survives
`_set_lr` — 3.000e-04 vs 3.000e-05 after 3 steps**, which is exactly what the old
code lost on step 1. Plus `use_checkpoint=None` respecting the YAML and an
explicit value still overriding.

**Per-call RNG checks** (in the mask suite): the dataset no longer carries
`self.rng`; a different worker/epoch seed yields different crops; the same seed
still reproduces exactly; different indices differ within one worker.

### One test corrected, not weakened

V4 asserted **step-to-step monotonic** loss decrease over a 3-step warm-up. That
is not a property this model has ever had — measured at lr=1e-3 on a fresh net,
both configurations wobble between individual steps:

```
crude_skip=True   0.8561 0.7116 0.6731 0.6385 0.6377 0.6434 0.5827
crude_skip=False  0.8078 0.7388 0.6715 0.6517 0.6128 0.6111 0.6111
```

The original 3-step window happened to be monotone for one seed, so the
assertion was testing trajectory luck; the crude skip shifted the trajectory and
exposed it. Replaced with a **trend** assertion over 6 steps (`last < first ×
0.9`), with the measurements recorded inline. Convergence proper remains **V7's**
job, and V7 still clears its threshold by 29 dB.

---

## Final verification — post-fix (all 10 items applied)

```
[PASS]  V6      losses                        [PASS]  V7/V8/V9    training engine
[PASS]  V5      mask + transforms             [PASS]  A10/V10     metrics + TTA
[PASS]  A5/V12/V14  histogram transformer     [PASS]  V11         scene fusion
[PASS]  A6/V3/V13   SFT + gate                [PASS]  spec §8     safety checklist (14/14)
[PASS]  V1/V2/V4/V15  full model

9/9 suites, 205 individual checks, 0 failures
```

**Model: 10,986,189 params (10.986 M), −2.7 % vs the 11.29 M budget.**

| Component | Params |
|---|---|
| encoder HTB | 1,766,052 |
| latent HTB | 7,498,816 |
| decoder NAFBlock | 1,095,120 |
| grounding Φ_M | 156,961 |
| SFT (7 × 1×1) | 63,792 |
| gate | 334 |
| aux head | 1,947 |
| **crude skip (new)** | **6,552** |
| resample/fuse/io | 396,615 |

Headline results: **V15 aux alignment exact at 0.00e+00**; **V9 checkpoint delta
still exactly 0.00e+00** (loss 0.338344 both ways, grad-norm 1.083813 both ways);
**V7 overfit 0.07409 → 0.00108 loss, 69.31 dB**; Φ_M LR ratio holds at 0.100
after 3 optimizer steps; safety checklist 14/14 with `bins` now read off the
model. SFT placement sweep still builds all four: enc 10.973 M · dec 10.936 M ·
both 10.986 M · none 10.922 M.

## Micro-verification on REAL data — CPU, fp32

**Result: PASSED. The pipeline is computationally verified end to end on real
Raindrop Clarity data and is ready for GPU scaling.**
`python tests/micro_train_test.py` · 32 checks, 0 failures.

Dataset found at `DGRNet/Dataset/Night_RainDrop_Train`: **82 triplets across 2
scenes** (00003: 42 frames, 00005: 40), 720×480 RGB PNG, filenames aligned
one-to-one across `Drop`/`Blur`/`Clear`.

**No parser rewrite was needed.** The layout is `<root>/{Drop,Blur,Clear}/<scene>/
<frame>.png`, which is exactly what `RaindropClarity` already indexed; only the
config `roots` needed pointing at it (`use_fixtures: false`). Added one argument,
`limit=N`, which takes a stride-spread slice so a 12-sample smoke test spans both
scenes instead of landing inside one.

### The Blur→x₀ mapping, verified rather than assumed

`Blur` is confirmed distinct from `Clear` (mean |Δ| = 0.034, constant across
frames — a static background defocus), so this split is genuinely
raindrop-focused; every sample indexes as `night_rd_focus`, `is_triplet=True`.
The test asserts the path of each tensor, because swapping `Blur` and `Clear`
would poison both the mask target and the aux head **with no error anywhere**.

Measured, on the same real frame:

```
mask from |Drop - Blur|   ->  95.4 % background   <- what the pipeline uses
mask from |Drop - Clear|  ->  88.8 % background   <- also lights up the defocus
```

That 6.6-point spread is the whole argument made numerically: on a
raindrop-focused frame the entire background differs from `Clear`, so `Clear`
would train Φ_M toward "everything is degradation".

### Five iterations, batch 1, 128 px, fp32, no AMP, no checkpointing

```
step 1/5  loss=0.333642  char=0.0861 log=0.0318 ssim=0.2089 fft=0.0347 aux=0.1722 mask=1.7306
step 2/5  loss=0.438070  char=0.1052 log=0.0346 ssim=0.1215 fft=0.0411 aux=0.4847 mask=1.7314
step 3/5  loss=0.501331  char=0.1278 log=0.0552 ssim=0.1754 fft=0.0549 aux=0.6151 mask=1.6811
step 4/5  loss=0.253657  char=0.0466 log=0.0090 ssim=0.1899 fft=0.0144 aux=0.0423 mask=1.7478
step 5/5  loss=0.265237  char=0.0518 log=0.0130 ssim=0.2554 fft=0.0210 aux=0.0433 mask=1.7407
```

All five losses finite, all five optimizer steps taken, EMA updated 5×, gate bias
moved 0.405465 → 0.405164, no non-finite gradient on any parameter.

> **These five numbers are five DIFFERENT images, so the sequence is not a
> convergence signal and must not be read as one.** Step-to-step variation here is
> sample variation. Convergence evidence is V7's single-batch overfit (69.31 dB on
> one memorised batch); accuracy evidence does not exist yet and cannot until
> Gate 1 on a GPU.

Per-term magnitudes are healthy at init: `char` 0.05–0.13, `mask` ≈ 1.73
(≈ BCE at p≈0.5 plus 1−Dice on a 93 %-background target — the expected value for
an untrained Φ_M), and after weighting no term dominates by more than the
budgeted amount.

### Native-resolution forward

720×480 pads to **480×736** internally — a real non-multiple-of-32 input, the
exact geometry that made the aux bug invisible for months of fixture testing.
`out` and `aux_x0` both return (1,3,480,720), all outputs finite. **V15's fix is
now confirmed on real geometry, not only on synthetic sizes.**

### Phase-B carry-over #1 resolved: MASK_FLOOR is inert on this split

Measured over 12 real images and 240 random 128 px crops:

```
full-image S      : min 2.6431  max 2.8824  mean 2.7320
per-crop raw.max  : min 1.5647  p05 1.9998  median 2.4549  max 2.7961
crops below 0.25  : 0/240        crops below 0.05 : 0/240
```

**Not one crop comes near either candidate floor.** On night raindrop-focused
data the 0.05-vs-0.25 question is therefore moot — both are inert, and the fixture
measurement that set 0.25 does not transfer because fixture sensor noise (0.004)
is nothing like this data. The floor remains correct as a guard; it simply never
fires here.

What *does* matter on real data is the **full-image cache**, and it is now
measurable: the faintest crop (1.5647) normalises to a mask max of **0.573**
against the cached full-image S, versus **1.000** if normalised per crop — a 1.75×
inflation of a weak-signal crop, which is precisely the inconsistency spec §1.3
introduced the cache to prevent.

*Scope: night, raindrop-focused, 128 px crops only. Day and background-focused
splits have blurrier, lower-contrast drops and must be re-measured when present —
a 64 px crop on background-focused data is the case most likely to approach the
floor.*

## Phase B scripts — written and dry-run on CPU for logic verification

**Phase B scripts written and dry-run on CPU for logic verification. Ready for
full-scale GPU execution.**

`python tests/test_phase_b_logic.py` · **72 checks, 0 failures**, against the real
`Night_RainDrop_Train` data.

Every dry-run drives the **production code path** — the same `train_stage0`, the
same `_train_curriculum` that `train_stage1`/`train_stage2` call, the same
`stage3` — at 2–3 iterations and 64–96 px. Nothing here is a re-implementation
for testing; a bug in these paths fails this suite.

### Stage 0 — `train_stage0()`, 2 iterations on real data

Ran the actual entry point. 2 optimizer steps, checkpoint written,
`grounding_only` switched off before saving so the file is a full DGRNet that
Stage 1 consumes unchanged (verified by loading it into a fresh model). The
durable property, checked against a same-seed reference model:

```
58 grounding tensors changed · 0 backbone tensors drifted
```

*(Gradients cannot be inspected after the run — `train_micro_batch` zeroes them on
every optimizer step. My first version of this check asserted on `p.grad` and
failed for exactly that reason; the weight-drift form above is both correct and
a stronger statement.)*

### Stage 1 — curriculum, LR schedule, EMA, checkpoint round-trip

Production config inspected: 3 phases 128/192/256, boundaries 80k/150k/200k,
effective batch 16/8/8, never exceeding 256 px. `phase_for_step` verified at all
six boundary steps.

Dry run used a compressed curriculum (2 steps @64 px → 1 step @96 px) **so the
phase transition itself executes**, which the production schedule would not reach
until step 80,000:

```
[stage1_dry] param group 'backbone' : 10,829,228 params, lr x1.0
[stage1_dry] param group 'grounding':    156,961 params, lr x0.1
[stage1_dry] curriculum -> patch 96, micro 1, accum 1
lr_at(0..3) = 3.000e-04  2.252e-04  7.575e-05  1.000e-06
live group LRs: backbone=7.575e-05  grounding=7.575e-06   (ratio 0.1000)
```

3 optimizer steps, **EMA updated exactly 3 times** (once per optimizer step), LR
monotonically decreasing from the configured peak, Φ_M held at exactly LR/10
*after* the run — the property that did not exist before the Phase A.1 fix.

Checkpoint round-trip verified end to end: the file carries
`model/opt/ema/scaler/step`, reloads into a fresh `Engine`, and the reloaded
weights are **bit-identical**. That is what makes a 4-day run resumable.

### Stage 1/2 entry points and the shipped YAML

`train_stage1`/`train_stage2` are intercepted and their `EngineConfig` inspected
without running 300 k iterations — this is the surface that regressed before (a
hard-coded `use_checkpoint`, a grounding LR that never applied):

| | stage 1 | stage 2 |
|---|---|---|
| curriculum | `STAGE1_CURRICULUM` | `STAGE2_CURRICULUM` (384 px) |
| lr / total | 3e-4 / 200 k | 1e-4 / 100 k |
| restarts | none (single cosine) | every 25 k |
| `grounding_lr_scale` | **0.1** | 1.0 (joint by then) |
| `use_checkpoint` | from YAML | from YAML |

The shipped `dgrnet_base.yaml` is also constructed against the real
constructors — `DGRNet(**yaml['model'])` builds at 10,986,189 params,
`DGRLoss(**yaml['loss'])` builds, `bins` is valid, fixtures are off and the
dataset path resolves. A YAML key the constructors do not accept now fails here
instead of ten minutes into a GPU run.

### Stage 2 — warm restarts and the perceptual ramp

```
step      0  lr = 1.000e-04   peak
step 12,500  lr = 5.050e-05   mid
step 24,999  lr = 1.000e-06   trough
step 25,000  lr = 1.000e-04   RESTART
step 50,000  lr = 1.000e-04   RESTART
```

4 restart cycles across 100 k, LR resets exactly to the peak at every boundary.
λ_p verified at the production schedule (0 through 30 k, 0.25 at 35 k, 0.5 at
40 k, 1.0 from 50 k).

The ramp was then dry-run with `ramp_start=1, ramp_end=3` so three iterations
span it — **this checks that the ENGINE advances the loss's step counter**, which
a correct-but-never-advanced ramp would pass in isolation and fail in practice:

```
iter 0  step=1  lambda_p=0.000  corr=0.0000  loss=0.447224
iter 1  step=2  lambda_p=0.000  corr=0.0000  loss=0.267630
iter 2  step=3  lambda_p=0.500  corr=0.1791  loss=0.281323
```

λ_p is 0 on the first iteration, the perceptual term is genuinely inert while it
is 0, and both switch on together when the ramp opens.

### Stage 3 — dry-run on the 2 REAL scenes

```
scene_index(): night/00003 -> 42 frames, night/00005 -> 40 frames
```

Grouping comes from the directory structure, as plan §4.3 requires. Run on both
scenes, 3 frames each, centre-cropped to 96 px (a full 720×480 Stage-3 pass on 4
CPU threads is hours; the logic is resolution-independent and the native geometry
is covered by the micro-verification).

```
confidence W: mean 0.976  min 0.081  max 1.000
max adjacent jump in W: soft 0.2357  vs hard-switch 1.0000
adapt step 0: loss=0.024325     adapt step 1: loss=0.023886
```

Median pseudo-GT correct shape, **variance guard smooth on real frames** (0.2357
< 0.25, against 1.0 for the hard-threshold form the spec rejects), transductive
fine-tune completes at `micro_batch=1` with no OOM, the adapted model differs
from the original **and the original is untouched** — scenes cannot contaminate
each other. A 1-frame scene falls through instead of crashing the median.

> The soft-jump margin on real data (0.2357) is tighter than on fixtures. Three
> frames is the minimum that produces variance at all; with 40 frames per scene
> the median is far better conditioned. **Re-check this number at B7 with real
> frame counts** — if it approaches 0.25, raise `smooth_sigma`, not the threshold.

### `tools/profile_mem.py` — CPU fallback added

CUDA path unchanged (`max_memory_allocated`). Without CUDA it now samples peak
process RSS on a background thread via `psutil` and labels the source `rss`, so
the script's logic is verifiable here:

```
stage   patch micro  ckpt   peak GB   src  status
dry        64     1  True     0.166   rss  ok
```

> **RSS is not VRAM.** It includes the interpreter, loaded libraries and allocator
> slack. It is useful for "does phase 1c blow up relative to 1a" and worthless as
> an absolute VRAM prediction. B1 on the real card still has to happen; this only
> guarantees the profiler will not crash when it does.

### Test suite

`tests/run_all.py` now runs **11 suites**. The two real-data suites
(`micro_train_test.py`, `test_phase_b_logic.py`) **skip cleanly with exit 0 when
`Dataset/` is absent**, so the ladder stays runnable on a machine that has only
the code.

## Carried into Phase B

1. ~~**`MASK_FLOOR = 0.25` was derived on fixtures.**~~ **Resolved for the night
   raindrop-focused split** — measured inert (0/240 crops within 6× of either
   candidate floor); see the micro-verification section. Still open for the day
   and background-focused splits, which are not on this machine.
2. **FFT weight (0.01) contributes ~0.4 %** of the loss. Ortho normalisation is
   deliberate and must not change; raise the weight if B4 shows under-contribution.
3. **SFT placement unresolved** — `enc`/`dec`/`both`/`none` all build and run; decide at B3
   with three 20 k runs at 128 px.
4. **FLOPs never measured** — no `fvcore`/`thop` and no GPU. The ~13–14 GFLOPs figure is
   still unverified; measure at B1.
5. ~~**Stage 3 grouping never validated against real data.**~~ **Scene structure
   CONFIRMED PRESENT** — the release is organised as `Drop/<scene>/<frame>.png`
   with 40–42 frames per scene, so `scene_index()` groups by directory exactly as
   plan §4.3 requires and **Stage 3 applies.** Still to check on the released
   *test* set, which is what actually scores.
6. **Only the night raindrop-focused training split is on this machine** (82 of
   the ~4,713 triplets, 2 scenes). No day data, no background-focused pairs, so
   the `x0 == b0` branch of the aux head and the balanced four-category sampler
   (spec §3) are still unexercised on real data.
7. **LPIPS not exercised** (`use_lpips: false`) — the package downloads weights on first
   use. Enable and smoke-test at Stage 2.
8. **The crude skip is unablated.** It is spec §1.2 and costs 6.5 k params, but no
   fixture test can show it helps — only that it is wired, gradient-carrying and
   a no-op at init. Ablate it alongside B4 (`crude_skip: false` is one config
   line); the spec sets no threshold for it, so decide one before measuring.
9. **`grounding_lr_scale = 0.1` is the spec's number, not a measured one.** Now
   that the ratio actually holds, B3 is the first run where it has any effect —
   if the Stage-0 mask degrades during early Stage 1, this is the knob.
10. **Stage-3 `micro_batch` defaults to 1.** Raise it at B7 once real scene lengths
    and VRAM headroom are known; the accumulation is exact for any value.
11. **`precompute_scales()` does one full pass over the training set** on first
    construction (~15 k image pairs), then reads `runs/mask_scales.json`. Expect
    that cost once, and keep the JSON between runs. Measured on 12 real images it
    is instant; at full scale budget one pass.
12. **Stage-3 variance-guard margin is tighter on real data** (max adjacent jump
    0.2357 against a 0.25 threshold, on 3 frames). Re-check at B7 with real
    40-frame scenes; if it approaches 0.25, raise `smooth_sigma`, never the
    threshold.
13. **The spec's gate is a single 3×3 conv, not 1×1.** Flagged because the
    micro-verification brief described it as 1×1. The built gate is
    `Conv2d(width+1, 1, k=3)` — one conv, zero weights, bias `ln(0.6/0.4)`,
    **334 params**, matching spec §1.5 and V3. A 1×1 would be 38 params and would
    drop the spatial context the gate uses to open on defocused regions. Left as
    specced; say so if the intent was genuinely to change the architecture.

Fixtures prove **correctness, never accuracy**. A fully green ladder means the code is
right, not that the model is good.

---

# UAV-Rain1k wiring + Phase-2 fine-tune path — 18 August 2026

Two-phase plan: pre-train on UAV-Rain1k, then fine-tune on Raindrop Clarity.
Ladder: **15/15 suites, 263 checks, 0 failures** — but see the coverage caveat
at the end of this entry before treating that as equivalent to the 398-check run.

### The package was broken on arrival

`import dgrnet` failed outright. The incoming UAV files had been written as
`DGRNET/data/uav_rain1k.py`, which on a case-insensitive filesystem renamed the
on-disk directory `dgrnet` -> `DGRNET`. Python's Windows importer performs a
case check, so the entire package became unimportable — no test, no tool, no
training entry point ran. Fixed by a two-step rename, and the new files were
re-staged under lowercase paths: git had recorded `DGRNET/...`, which on the
Linux GPU box would have produced a SECOND directory and broken imports there.

### Resume bug: `best` never survived

`save_latest()` ran BEFORE `run_val()` in the training loop, so the persisted
`best` always predated the current step's validation. A resume restored
`best = -inf`, and the first post-resume validation then overwrote
`{tag}_best.pth` with a worse model — precisely the failure that putting `best`
into the checkpoint was meant to prevent. Observed live
(`best score so far -inf at step 2`), fixed by validating first, and covered by
a data-free ordering assertion in V18.

### MASK_FLOOR was measurable but not applicable

`tools/measure_mask_floor.py` could derive a per-dataset value; nothing could
use it, because `normalise_mask` read the module constant. `floor` is now a
parameter threaded through both dataset classes, both builders, and the configs
(`mask_floor:`).

This matters far more for UAV-Rain1k than it did for Clarity. On Clarity every
crop contains drops (measured: quietest crop 2.9x above the floor), so the floor
is inert. Aerial imagery has genuinely rain-free regions, so there the floor
actually engages — and a wrong value trains Phi_M to hallucinate rain from
sensor noise with no signature in the loss curve.

### UAV-Rain1k loader corrections

* `x0` and `b0` are the same file on paired data; it was decoding that image
  twice per sample, every epoch. Decoded once and shared.
* An early `return` on a missing `data_root` left `cache_path`/`scale_cache`
  undefined, so a wrong path surfaced later as an unrelated `AttributeError`.
  All attributes are now set before any return.
* `_load` was re-implemented instead of imported.

### Added

* `configs/dgrnet_clarity_gpu.yaml` — Phase 2, with the GPU box's real paths
  from `files_and_folders.txt` (including the doubled folder names), `w_aux`
  back to 0.30, strict Gate 0, the full 200k curriculum.
* `init_from` — explicit cross-dataset fine-tune entry, taking precedence over
  `ckpt_in`. Previously the only route was pointing `stage0_ckpt` at a Stage-1
  checkpoint, which reads as a bug and breaks the moment Stage 0 is re-run.
  Loads WEIGHTS ONLY: optimizer, EMA count, step and LR schedule all restart,
  because a fine-tune is a new run and Adam moments from another data
  distribution should not carry over.
* `tools/evaluate.py` — scores the reserved `test/` split. In-training
  validation uses a holdout carved from `train/` and `stage1_best.pth` is
  *selected* on it, so it is not an unbiased estimate.
* `GPU_RUNBOOK.md` — the ordered two-phase command sequence.
* `tests/test_uav_rain1k_dataset.py` registered as V19.

### The aux head is inert on UAV-Rain1k

UAV-Rain1k is paired: `x0 == b0`. `L_aux = char(aux_x0, x0)` therefore becomes a
second copy of the main reconstruction loss at a different tap — ordinary deep
supervision, not the operator decomposition that is DGRNet's distinguishing
idea (spec 0.3). `w_aux` is 0.05 for UAV and 0.30 for Clarity.

**A good UAV-Rain1k result does not validate the aux-head design.** That
mechanism is only exercised in Phase 2.

### Gate 0 will likely be marginal on UAV-Rain1k

The 0.55 bar was set for lens raindrops — compact blobs. Rain streaks are thin
and elongated, and IoU is harsh on thin structures. The UAV config ships
`gate0_strict: false` so a low score does not block the run. Sweep the
binarisation threshold before concluding Phi_M failed to learn.

### COVERAGE CAVEAT — read before trusting "15/15"

Four suites SKIPPED cleanly (exit 0) because their assets are not on this
machine, so the run is 263 checks against 398 in the previous full pass:

| Suite | Why it skipped |
|---|---|
| V17 vs Histoformer/NAFNet | `NAFNet/` absent |
| V18 resume run (data half) | `Dataset/` absent |
| real data micro-verification | `Dataset/` absent |
| Phase B logic dry-runs | `Dataset/` absent |

**The two most valuable suites did not execute**: V17 (numerical equivalence of
DHSA/DGFF/NAFBlock against upstream) and Phase B (Gate 0 enforcement, the
inference CLI, real-data dry runs). The UAV pipeline was verified separately
end-to-end against synthetic data — dispatch, Stage 0, Gate 0, Stage 1,
validation, resume and `init_from` all confirmed — but that is not a substitute.

**Re-run `python tests/run_all.py` on the GPU box, where `Dataset/` exists**, and
re-clone NAFNet if V17 coverage is wanted, before reading any result as verified.

---

# Implementation phase CLOSED — 15 August 2026

**Tier 1 complete. Repository frozen. Strictly blocked on GPU provisioning.**

Full ladder at freeze: **14/14 suites, 398 individual checks, 0 failures.**

```
[PASS]  V6      losses                     [PASS]  V16      norm option + validate
[PASS]  V5      mask + transforms          [PASS]  V17      vs Histoformer/NAFNet
[PASS]  A5/V12/V14  histogram transformer  [PASS]  V18      resume after interrupt
[PASS]  A6/V3/V13   SFT + gate             [PASS]  spec §8  safety checklist (14/14)
[PASS]  V1/V2/V4    full model             [PASS]  real data   micro-verification
[PASS]  V7/V8/V9    training engine        [PASS]  Phase B     logic dry-runs
[PASS]  A10/V10     metrics + TTA
```

**Model: 10,132,701 params.** Encoder/latent blocks verified numerically identical
to published Histoformer, decoder blocks to NAFNet, by weight-copy and tensor diff.

| | |
|---|---|
| Architecture (Phase A) | complete; V1–V18 green |
| Training scripts (Phase B) | complete; CPU dry-run on real data |
| Blocks vs upstream | verified numerically (V17) |
| Gate 0 | **implemented and enforced** |
| Gate 1 / 2 | measurable — validation pass wired, EMA, scene-split |
| Resume | implemented and verified (V18) |
| Inference | `infer/predict_cli.py`, verified on non-multiple-of-32 input |
| Handoff docs | `TRAINING_GUIDE.md`, `LLM_TRAINING_BRIEF.md`, laptop config |
| **Blocker** | **GPU. Nothing here is waiting on more code.** |

### What is certified, and what is not

Certified: every code path executes correctly — shapes, dtypes, the fp32 stable
sort, SFT alignment, divisibility, finite losses, live gradients, EMA cadence, LR
schedules, checkpoint round-trips, resume-after-interrupt, scene grouping, median
fusion, transductive adaptation, the challenge metrics, the mask-IoU gate, and
the inference CLI — on real data, through the production functions. Plus: the
encoder and decoder blocks match their published references numerically.

**Not certified: accuracy.** No number in this repository is evidence that DGRNet
restores raindrop images well. The 200-step CPU run (23.53 → 23.66 dB on one
held-out scene) demonstrates that training works, not that it works *well*. The
only real evidence is Gate 1, and it does not exist yet.

### First actions when a GPU is provisioned

1. `python -m dgrnet.tools.profile_mem --device cuda` — **before any long job.**
   VRAM has never been measured; every batch-size recommendation in the laptop
   config is estimated. Measure FLOPs here too (the old ~13–14 G estimate was
   withdrawn, not replaced).
2. `python -m dgrnet.tools.measure_mask_floor --config <cfg>` — **before Stage 0.**
   `MASK_FLOOR = 0.25` is confirmed inert on the night raindrop-focused split
   only; day and background-focused data remain unmeasured (carry-over #1).
3. Stage 0 → Gate 0 fires automatically.
4. Stage 1 → **Gate 1 (≥ 26.5 dB) is the decision point** for the remaining ~8
   days of compute. Decide the tolerance *before* seeing the number.

Then, in order: B3 sweeps (`sft_placement`, `norm`, `ffn_full_width`,
`grounding_lr_scale`) · B4 ablations (crude skip, aux head, gate, FFT weight) ·
Stage 2 with `use_lpips: true` · Stage 3 scene TTA.

### Still open, recorded so it is not forgotten

- Gate 1's 26.5 dB threshold is **inferred, not derived**, and is certainly wrong
  for a Day-only laptop run at ⅛ the steps.
- FLOPs never measured.
- `MASK_FLOOR` unvalidated on Day / background-focused data.
- Day + Night combined training — the real recipe — never run. The four-category
  balanced sampler and the `x0 == b0` aux-head branch are unexercised on real data.
- Stage 3 scene grouping unverified on the released *test* split.
- No submission packaging.
- **The MSDT baseline validation number is still unknown.** That run reached ~48
  epochs and its logs captured no `VAL` line. Until it is recovered from that
  machine, "DGRNet improves on what we had" is unevidenced.

---

# Tier 1 prep — Gate 0, inference CLI, mask floor — 15 August 2026

Three gaps that blocked handing this repository to someone else to train.

### 1. Gate 0 now exists and is enforced

Spec §3 gates Stage 0 on mask IoU ≥ 0.55. **Nothing measured it.** `stage0.pth`
was written unconditionally, and Stage 1 then conditioned *every encoder level*
on that mask through SFT — so a Φ_M that learned nothing would have been injected
into the backbone's most fragile phase, surfacing only as a disappointing Gate 1
days later.

- `eval/metrics.py::mask_iou_counts` / `mask_iou` — returns per-image
  intersection/union counts, so the caller aggregates correctly. Averaging
  per-image IoU ≠ `Σinter / Σunion`, and the gap is large here: a frame with
  almost no drops has a tiny union, so one noisy pixel swings its IoU and then
  carries the same weight as a frame full of drops. **The gate reads the
  aggregate**; the per-image mean and worst frame are reported alongside because
  a healthy aggregate can hide a few frames at ~0.
- `train/engine.py::validate_mask` — evaluates the **EMA shadow**, because
  `init_from_ema: true` means the shadow is the mask Stage 1 actually consumes.
  Uses the `grounding_only` fast path.
- `train_stage0` evaluates before saving. On failure the weights go to
  `stage0_FAILED_GATE.pth` and `stage0.pth` is **not** written, so the pipeline
  stops instead of continuing on a bad mask — while never destroying hours of
  laptop compute to enforce a gate. `gate0_strict: false` overrides knowingly.
- `tools/eval_gate0.py` — re-evaluate any checkpoint later. `--sweep` reports IoU
  across binarisation thresholds, which separates *"Φ_M never learned"* from
  *"Φ_M learned but is mis-calibrated"* — very different problems, and the second
  is much easier to fix. Exit code gates a shell pipeline.

Verified end to end: a 2-step Stage 0 scores **IoU 0.0051**, the gate fires, and
`stage0.pth` is correctly withheld.

### 2. Inference CLI — the first way to actually use a trained model

`dgrnet/infer/predict()` existed as a function over tensors; there was **no way to
turn a checkpoint into a viewable image**. A finished four-day training run
produced a `.pth` and nothing else.

`dgrnet/infer/predict_cli.py` — loads a checkpoint (Engine format or bare state
dict, EMA by default), globs a directory, writes restored PNGs. Padding to 32 and
unpadding are internal, so **the file out is the size of the file in**. `--tta`
for the 8-fold geometric + multi-scale median ensemble, `--save-mask` to see what
Φ_M predicts, `--live` for raw weights.

Tested in `test_phase_b_logic.py` §5 on a deliberately awkward **101×70** input
(not a multiple of 32): exits 0, output is 101×70, readable RGB PNG, non-degenerate
pixels, mask written, TTA path exercised separately, and a bad input path exits 1
without a traceback.

### 3. `MASK_FLOOR` measurement automated for real data

`tools/measure_mask_floor.py` took no arguments and only ran on fixtures. It now
accepts `--data <dir>` or `--config <yaml>`.

The real-data path deliberately does **not** hand-label crops as drop-free —
that would be circular, since the label is the thing being derived. It samples
random crops, takes each crop's `max |x̃ − x0|`, and looks for the largest
*multiplicative* gap in the distribution (multiplicative because these span
orders of magnitude; an absolute rule just finds the biggest number).

**Measured on `Night_RainDrop_Train`, 720 crops of 128 px from 60 images:**

```
p1 1.1451   p25 2.2941   p50 2.4275   p75 2.5765   p99 2.7961
min 0.7137                                          max 2.8824
largest multiplicative gap: 1.1882 -> 1.3176  (1.11x)
```

No bimodal gap — and the tool now distinguishes the two causes rather than
reporting both as alarming. Here it is **benign**: the quietest crop is 0.7137,
**2.9× above** `MASK_FLOOR = 0.25`, so every crop on this split contains drops,
there is no noise cluster to separate, and the floor is inert (0.0 % of crops
below it). It cannot amplify anything. The alarming branch fires only when the
distribution straddles or sits below the floor.

**Day data is not on this machine, so the Day measurement is still open** —
carry-over #1 remains open for the day and background-focused splits. The command
is now one line and must be run before Stage 0 on the GPU box:

```bash
python -m dgrnet.tools.measure_mask_floor --config dgrnet/configs/dgrnet_laptop_day.yaml
```

### Also in this pass

- **Resume** (`test_v18_resume.py`, 14 checks). `{tag}_latest.pth` was written
  every `ckpt_every` steps and **never read back** — every interruption threw the
  whole run away. Now restores model, optimizer, EMA, scaler, step, curriculum
  phase, LR position and best score; `Ctrl+C` saves before exiting. `best` rides
  in the checkpoint, or the first post-resume validation would overwrite
  `_best.pth` with a worse model.
- **Curriculum and AMP dtype from YAML** (`stage1_curriculum`, `stage2_curriculum`,
  `amp`, `amp_dtype`) — the operator must never edit `engine.py`. `amp_dtype`
  matters concretely: bf16 is emulated and *slower than fp32* on RTX 20-series
  and GTX cards.
- **Empty-dataset guard.** A wrong `roots:` path surfaced as a bare
  `StopIteration` from inside the training loop — unreadable, and it looks like a
  code bug rather than a config mistake. Now a clear message pointing at
  `TRAINING_GUIDE.md` §6.
- **`TRAINING_GUIDE.md`** (operator, assumes nothing) and
  **`LLM_TRAINING_BRIEF.md`** (for an assistant helping them), plus
  `configs/dgrnet_laptop_day.yaml` — Day split, 25 k steps to 192 px, 6–8 GB.

---

# V17 — verified against the real Histoformer / NAFNet repos, 14 August 2026

`tests/test_v17_reference_equivalence.py` loads the upstream clones, copies
weights across, and diffs tensors. **30 checks, 0 failures.** Every other suite
is structural — shapes, finiteness, bin divisibility — and a block that is wrong
but self-consistent passes all of them. This is the only suite that could have
caught the items below, and it did.

Clones are gitignored; V17 skips cleanly (exit 0) when they are absent.

### Confirmed identical — weights copied, `max|Δ| = 0.000e+00`

| Module | Reference | Result |
|---|---|---|
| `LayerNorm2d` | `NAFNet/basicsr/models/archs/arch_util.py` | identical, `eps=1e-6` |
| `NAFBlock` | `NAFNet_arch.py` | identical at c=36/72/144; **parameter names match**, so `load_state_dict` is direct |
| `DGFF` | Histoformer `FeedForward` | identical — *when the reference is built at `E/2`* (see below) |

### Divergences — real, now pinned by assertions

**1. DGFF is exactly half the reference width.** Measured `ratio = 1.998×`
(ours 85,200 vs reference 170,256 at dim=144, r=2.667). The reference's
`project_in` emits `hidden_features*2`; ours emits `h`. So our block at
expansion `E` *is* the reference at `E/2` — bit-exact, verified. The spec's
claim to run "IIRLab's proven `r=2.667`" therefore does not reproduce their FFN.

**2. DHSA carries a conv pair the reference does not have.** Upstream
`Attention_histogram` has exactly three submodules: `qkv`, `qkv_dwconv`,
`project_out`. The spec described that qkv conv as a separate "dynamic-range
convolution (1×1 → 3×3 depthwise)", so we built `dr_pw`/`dr_dw` **and** our own
`qkv_pw`/`qkv_dw` — the same pair twice. The param gap is exactly the extra
convs (154,804 vs 132,484 at dim=144 = 22,320). Model-wide: **853,488 params,
7.77 % of the 10,986,189 budget.**

**3. The spatial pre-sort is never restored.** Upstream ends `forward` with
`scatter(out_replace, -1, idx_w, …)` then `scatter(…, -2, idx_h, …)`. Ours sorts
inside `_dynamic_range_conv` (`-1` then `-2`; upstream does `-2` then `-1`) and
never undoes it. Because the block is residual, our attention output is
spatially permuted relative to the tensor it is added to — which the reference
explicitly avoids. Note the reference's own unsort is partly heuristic (the 1×1
`qkv` has already mixed the halves), so the *sign* of the fix is not certain,
but the divergence is real and unintended.

**4. Bin semantics are a different mechanism.** Upstream sets
`self.factor = num_heads` — there is no free bin count. Its rearrange
`"b (head c) (factor hw) -> b head (c factor) hw"` folds the bin factor into the
**channel** axis. Ours treats `bins=8` as batch-like groups with independent
`head_dim²` attentions. Our `bins` config knob has no upstream counterpart.

**5. `softmax_1`, not `softmax` — and it invalidates our padding rationale.**
Upstream uses `exp(x) / (sum(exp(x)) + 1)`. Verified: an all-zero row gives
`1/(n+1) = 0.2` and rows sum to `0.8 < 1`. Combined with
`F.pad(..., 'constant', 0)`, **upstream's sequence padding cannot produce NaN**.
So the spec's justification for pad-to-32 — "sequence padding drags in the
`softmax([-inf,…]) = NaN` path" — describes a masking approach upstream does not
use. Pad-to-32 is not wrong; its stated reason is.

**6. Histoformer's LayerNorm has zero learnable parameters.** `weight` and
`bias` are **commented out** in the upstream source. We use NAFNet's affine
`LayerNorm2d` (288 params at dim=144) inside a Histoformer block. Both normalise
over the channel axis, so the axis is right; the affine is an addition.

### Where ours is better, kept deliberately

- `stable=True` + fp32 sort. Upstream has neither. Reasons unchanged
  (checkpoint-recompute determinism; bf16 collapsing 147 k values to ~1.3 k).
- **We do not mutate the input.** Upstream does: `x[:,:c//2] = x_sort` writes
  into the caller's tensor (measured `max|Δ| = 6.752`). V17 asserts ours stays
  clean.
- Upstream `Attention_histogram.normalize()` is dead code — defined, never
  called. Recorded so nobody "restores" it later.

### Fixed — DHSA rewritten, 14 August 2026

Items 2–5 were one coherent rewrite of `DHSA`, done together because they are
the same block. Submodule names now match upstream (`qkv`, `qkv_dwconv`,
`project_out`), so the state dict transfers with no mapping table.

**DHSA is now numerically identical to upstream.** With the same sort kernel
forced into both:

```
DHSA dim= 36 h=1: max|delta| = 1.788e-07
DHSA dim=144 h=4: max|delta| = 7.451e-08
DHSA dim=288 h=8: max|delta| = 3.725e-08
```

The one remaining difference is our deliberate `stable=True`. On **tied** values
it returns a different permutation than upstream's unstable sort, and `idx`
drives both the gather and the unsort — so the outputs then diverge by ~4e-4.
Measured cause: **one tied value in 36,864**. That single swap is the concrete
argument for requirement (ii): under gradient checkpointing an unstable sort can
pick differently on recompute, and gradients would be computed against a
different ordering than the forward used.

**Parameter budget: 10,986,189 → 10,133,701** (−853,488, exactly the deleted
`dr_pw`/`dr_dw`).

Item 1 (DGFF width) became `ffn_full_width`, defaulting **off**:
`false` → 10,133,701 · `true` → 13,441,053. V17 proves `full_width=True`
reproduces upstream's `FeedForward` bit-exactly. Item 6 (affine LayerNorm) kept
as an improvement over upstream's zero-learnable norm.

### Two of my own errors that V12 caught, recorded

1. I "corrected" the pad-to-32 rationale to say padding to 8 would also satisfy
   the attention's divisibility. **Wrong.** Measured: at pad=8, factors 2, 4 and
   8 all fail (129×193 → 136×200 → 17×25 at level 3, HW=425); only factor 1
   survives. Pad-to-32 **is** load-bearing for the attention. The original spec
   claim was right in substance; only its NaN-path justification was wrong.
2. I added `assert (dim // num_heads) % 2 == 0` to the new `DHSA.__init__`,
   reasoning the `c//2` split had to stay head-aligned. It does not — that split
   feeds the per-channel spatial sort, which knows nothing about heads — and
   upstream has no such constraint. It rejected `dim=36, heads=4`. Removed.

The `bins` hyperparameter is gone repo-wide (model, YAML, V12, V16, Phase B):
upstream has no such knob, the factor **is** `num_heads`.

### CPU training run on real data — 14 August 2026

First end-to-end training of the corrected architecture. Stage 0 (40 steps,
34.8 s) → Stage 1 (200 steps @ 64 px, batch 2, 1934 s, **9.67 s/step** on CPU),
on `Dataset/Night_RainDrop_Train` — 82 triplets, 2 scenes, split by scene into
42 train / 40 val.

**Validation — EMA weights, no TTA, held-out scene, full 480×720 frames:**

| step | PSNR(Y) | SSIM(Y) | Score |
|---|---|---|---|
| 50 | 23.5326 | 0.7305 | 30.8380 |
| 100 | 23.6024 | 0.7331 | 30.9335 |
| 150 | 23.6486 | 0.7350 | 30.9989 |
| 200 | 23.6632 | 0.7356 | 31.0190 |

Monotonic at every checkpoint: **+0.13 dB PSNR, +0.005 SSIM, +0.18 score.**

Health: 200/200 steps · EMA once per optimizer step · **0 dead gradients** ·
**0 non-finite weights** · 154 DHSA tensors trainable · Stage 0 → Stage 1
checkpoint handoff clean (model *and* EMA shadow re-seeded).

**The training loss is noisy and does NOT descend cleanly**
(0.2665 → 0.2296 → 0.2581 → 0.2245 → 0.2343 → 0.2400 → 0.2723 → 0.2445; step 175
is the worst `char` of the run at the second-lowest LR). That is 42 frames from a
*single scene* at batch 2 — per-batch variance dominates and the cosine LR
anneals to 1e-6 over 200 steps, freezing at a random point in that noise. The
`ssim` term rising is the perceptual ramp, not a regression. `mask` sits at ~1.63
because Φ_M is on `lr × 0.1` and had 40 Stage-0 steps.

**Trust the validation trend here, not the loss curve** — validation is
EMA-smoothed over the whole run, the loss is one noisy micro-batch.

**This establishes nothing about accuracy.** 23.66 dB on one held-out scene at
200 steps is not comparable to anything; Gate 1 is 26.5 dB after 200 k steps at
128→256 px on the full dataset. LPIPS was disabled (no AlexNet download), so the
score is inflated relative to a leaderboard number. What it *does* establish:
the V17-corrected architecture trains end to end on real data with no NaNs and
no dead paths, and the validation pass produces a real challenge score that
moves the right way.

### Budget check restated

`11.29 M` is now asserted as a **ceiling**, not a ±5 % band. The old band failed
the model *for getting smaller*. V17 also measured where the spec's "11.69 M
stock Histoformer" actually comes from: Histoformer's own default (dim=48) is
**29.868 M**; 11.786 M corresponds to **dim=30 with full-width DGFF**. Our
10.13 M at width 36 with half-width DGFF is a different allocation, not that one.

---

# Ported from MSDT/Rain-SVNIT — 14 August 2026

Two things were taken from the `MSDT-20260814T125747Z-1-001/` variant. Nothing
else from it was adopted; see the review notes at the end of this section.

### 1. `norm: instance` — illumination-robust normalisation (config option)

`models/blocks/htb.py::make_norm` selects `LayerNorm2d` (default) or
`nn.InstanceNorm2d(affine=True)` for the **encoder and latent HTBs only**.
Threaded through `DGRNet(norm=...)` and `configs/dgrnet_base.yaml`.
Identical parameter count either way — **total stays 10,986,189**.

**The stated rationale for this change is wrong, and the corrected version is
narrower.** MSDT's README argues InstanceNorm handles Day/Night because night
frames are dark. But `LayerNorm2d` is *already* invariant to a uniform
brightness change — its per-pixel mean shifts by the same constant and cancels.
Measured: `max|Δ| = 0.000001` for a `+0.7` offset, for **both** norms.

What actually differs is **per-channel** affine change. Under
`x'[c] = g[c]·x[c] + a[c]`:

| | uniform `x + 0.7` | per-channel `g[c]·x + a[c]` |
|---|---|---|
| `LayerNorm2d` | invariant (Δ = 1e-6) | **not** invariant (Δ = 2.587) |
| `InstanceNorm2d` | invariant (Δ = 1e-6) | invariant (Δ = 0.0003) |

That is the real day/night difference — colour cast (sodium lighting is
red-heavy, blue-starved) plus per-channel contrast, not uniform dimming. V16
tests exactly that distinction; a test using a uniform offset passes for both
norms and proves nothing.

**Default is `layer`, deliberately.** Flipping it would invalidate the existing
baseline and make the A/B impossible. Sweep at B3 next to `sft_placement`.
Not applied to the NAFBlock decoder: there the same operation removes the
absolute intensity the reconstruction must reproduce, downstream of the global
residual that is the only path carrying it. MSDT applies it decoder-side, but
its decoder is transformer blocks doing a different job.

### 2. The validation pass — Gates 1 and 2 now have something behind them

**`_train_curriculum` imported `evaluate` and never called it.** There was no
validation loop at all, so Gate 1 (`PSNR ≥ 26.5 dB`, the checkpoint that decides
whether ~8 days of further compute are worth spending) had no code to measure it.

- `train/engine.py::validate` — per-image mean PSNR(Y)/SSIM(Y)/LPIPS and
  `Score = PSNR + 10·SSIM − 5·LPIPS`, via the existing `eval/metrics.py`
  (already more protocol-correct than MSDT's: studio-swing BT.601 luma and a
  `'valid'`-window SSIM, the MATLAB/basicsr convention).
- Runs on **`eng.ema.shadow`, not the live model** — both gates are specified
  "EMA weights, no TTA". Asserts `batch_size == 1`; averaging per-batch means
  over ragged batches weights the short final batch like a full one.
- Saves `{stage}_best.pth` on every improvement; validates once more at the end.
- LPIPS is constructed **and smoke-tested at start-up**, not at the first
  validation 5 k steps in. If it cannot be built, one loud warning and
  `lpips = 0` — wrong-but-known rather than a four-day run dying at step 5000.

### 3. Scene-level train/val split (`RaindropClarity(split=...)`)

There was no split at all — `roots` was both. Splitting **by scene, never by
frame**: consecutive frames of one scene are near-duplicates, so a frame-level
val set is mostly images whose neighbours were trained on and every gate reads
high. Deterministic from `seed`, so the train and val instances partition the
same scene list without communicating. Runs before `limit`, or a small dry-run
limit leaves the val side empty. `build_dataset` now passes `split="train"`
unless an explicit `val_roots` was given.

### 4. Pre-existing bug found while wiring this up

`_train_curriculum` loaded `ckpt_in` into `model` **after** `Engine.__init__` had
already deepcopied it into `ema.shadow` — so the EMA copy kept the *random* init
and the Stage-0 warm start existed only in the live model. EMA's warm-up decay
pulled it back within a few hundred steps, which is why it never looked broken.
Now re-seeded explicitly. This matters more than it did before: `validate` reads
the shadow.

### Not adopted from MSDT, and why

Its multi-patch branch runs `Encoder[2]` four times at H/2×W/2 (**16× the tokens
of its own backbone pass**) and `Encoder[1]` at 4×, then bilinearly downsamples
the result into the backbone — which is why it costs 67 min/epoch on two GPUs.
It also shares those encoder weights between two unrelated input distributions,
and discards `Blur/` entirely (`dataset_clarity.py:60`, "Blur excluded"), which
is the signal this whole architecture is built around. Its README also diverges
from its code in three material ways (pair count, the SSIM loss term it claims to
add, the sampler), so do not read it as a description of what runs.

---

# Session Sign-Off — 13 August 2026

> **SUPERSEDED 14 Aug 2026.** The model described below no longer exists: V17
> rewrote DHSA against the upstream source and the count is now **10,132,701**,
> not 10,986,189. The ladder is **13/13** (V16 and V17 added). Kept verbatim as
> the record of a state that looked fully verified and was not.

**All Phase A and Phase B scripts are written, verified, and dry-run on real CPU
data (72 checks passed). The codebase is ready for full-scale GPU execution.**

Full ladder at sign-off: **11/11 suites, 307 individual checks, 0 failures.**

```
[PASS]  V6      losses                     [PASS]  A10/V10     metrics + TTA
[PASS]  V5      mask + transforms          [PASS]  V11         scene fusion
[PASS]  A5/V12/V14  histogram transformer  [PASS]  spec §8     safety checklist (14/14)
[PASS]  A6/V3/V13   SFT + gate             [PASS]  real data   micro-verification
[PASS]  V1/V2/V4/V15  full model           [PASS]  Phase B     logic dry-runs (72)
[PASS]  V7/V8/V9    training engine
```

**Model: 10,986,189 params (10.986 M)** — 2.38× smaller than the 26.1 M Restormer
it replaces, 14.7× smaller than the 161.9 M NTIRE 2026 pipeline.

### State of the project

| | |
|---|---|
| Architecture (Phase A) | complete, V1–V15 green |
| Training scripts (Phase B) | written, CPU dry-run on real data |
| Real-data pipeline | verified end to end (dataloader → optimizer step) |
| Repository | initialised, 56 files, `Dataset/` + checkpoints ignored |
| **Blocker** | **GPU (RTX 4090 / A100, 24–40 GB, ~10 days)** |

Nothing in this codebase is waiting on more code. It is waiting on hardware.

### Immediate next actions when the GPU is provisioned

**1. `python -m dgrnet.tools.profile_mem --device cuda`** — run this FIRST, before
any long job. It reports peak VRAM per curriculum phase with checkpointing on and
off. The CPU dry-run only proved the script runs; it measured host RSS (0.166 GB
at 64 px), which does not predict VRAM. If a phase OOMs, **lower `micro_batch`
and raise `accum` to hold the effective batch constant — never lower the patch
size.** Also measure FLOPs here (carry-over #4); the ~13–14 GFLOPs figure has
never been verified.

**2. Stage 0 — grounding warm-up**, `python -m dgrnet.train.stage1_pretrain
--stage 0`, ~10 k iterations, ≈2 h. **Gate 0: mask IoU ≥ 0.55 on validation at
threshold 0.5.** Before trusting that gate, re-run
`tools/measure_mask_floor.py` on the full training set — `MASK_FLOOR` is
confirmed inert on the night raindrop-focused split but unmeasured on day and
background-focused data (carry-over #1).

**3. Stage 1 — main pre-training**, `--stage 1`, 200 k iterations, curriculum
128 → 192 → 256, ~4 days. **Gate 1: validation PSNR ≥ 26.5 dB with EMA weights,
no TTA.** This is the checkpoint that decides whether the remaining ~8 days of
compute are worth spending — spec §4 says never skip it, and the tolerance should
be decided *before* seeing the number (carry-over: Gate 1 is inferred, not
derived; if Stage 1 lands at 26.2 the call is genuinely ambiguous).

Then, in order: B3 SFT placement sweep (`enc`/`dec`/`both`/`none`) · B4 ablations
including the unablated crude skip · Stage 2 (100 k @ 384 px, Gate 2: ≥ 27.3 dB,
LPIPS ≤ 0.30, enable `use_lpips` here) · Stage 3 scene TTA (≥ +0.8 score).

### What this ladder does and does not certify

It certifies that every code path executes correctly: shapes, dtypes, the fp32
stable sort, SFT alignment, bin divisibility, finite losses, live gradients,
EMA cadence, LR schedules and their ratios, checkpoint round-trips, scene
grouping, median fusion, the variance guard, and transductive adaptation — on
real data, through the production functions.

It certifies **nothing about accuracy**. No number in this document is evidence
that DGRNet restores raindrop images well. The only such evidence is Gate 1, and
it does not exist yet.
