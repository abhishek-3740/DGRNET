# DGRNet — Degradation-Grounded Restoration Network
### Final architecture specification & training procedure
**Target:** Day/Night Dual-Focused Raindrop Removal (Raindrop Clarity / NTIRE benchmark)
**Version:** 1.0 — 13 August 2026
**Supersedes:** the backbone proposals discussed in `Technical_Report_Literature_Synthesis.md` §5

---

## 0.0 Glossary — every acronym in this document, in plain English

Read this first if any line below looks like alphabet soup. Nothing here is
simplified to the point of being wrong; it is the same claim in ordinary words.

### The problem and the data

| Term | Plain meaning |
|---|---|
| **Raindrop removal** | Take a photo shot through a wet window/lens and produce the photo you would have got through a dry one. |
| **`x̃` (x-tilde)** | The input image: has raindrops on it. This is the only thing the model sees at test time. |
| **`x₀` (x-zero)** | Same scene, raindrops **removed**, but the background is still out of focus. An in-between state. |
| **`b₀` (b-zero)** | The answer: clean, sharp background. What we are trying to produce. |
| **Triplet** | The three images above for one frame. The dataset gives all three for training. |
| **Raindrop-focused** | The camera focused on the *drops*, so drops are sharp and the whole background is blurry. |
| **Background-focused** | The camera focused on the *scene*, so the background is sharp and the drops are soft blobs. Here `x₀` and `b₀` are the same image. |
| **Degradation** | Whatever ruined the image — here, drops covering pixels **and** the lens being out of focus. |
| **Occlusion** | A drop *covering* part of the scene, hiding it. As opposed to blurring it. |
| **Mask `M`** | A greyscale picture, same size as the input, where bright = "a raindrop is here" and dark = "clean background here". |

### Network structure

| Term | Plain meaning |
|---|---|
| **U-Net** | The standard image-to-image shape: shrink the picture step by step (encoder), then grow it back (decoder), with shortcuts connecting matching sizes. Named for the U you get when you draw it. |
| **Encoder / decoder** | Shrinking half / growing half of the U. |
| **Latent** | The smallest, deepest point at the bottom of the U. Most channels, fewest pixels. |
| **Channels (`C`)** | How many numbers describe each pixel. An ordinary photo has 3 (red, green, blue); inside the network a pixel can carry 36 or 288. More channels = more capacity, more parameters. |
| **Skip connection** | A shortcut that copies detail from the shrinking half straight across to the growing half, so fine texture is not lost at the bottom of the U. |
| **Residual / `x + f(x)`** | Instead of predicting the output directly, predict the *change* and add it to the input. Much easier to learn, and the network starts near "do nothing". |
| **Block** | One repeated unit of the network. We stack 22 of one kind (HTB) and 14 of another (NAFBlock). |
| **Backbone** | The main network doing the restoration, as opposed to the small helper branch (Φ_M). |
| **Parameter** | One learnable number. "10.1 M params" = the model has 10.1 million dials that training adjusts. |
| **HTB** | **H**istogram **T**ransformer **B**lock. Our encoder block = DHSA + DGFF. From the Histoformer paper. |
| **NAFBlock** | **N**onlinear **A**ctivation **F**ree block. A cheap, fast, purely convolutional block used in our decoder. From the NAFNet paper. |
| **Φ_M (phi-M)** | The small side-network that predicts the raindrop mask `M`. "Grounding branch" — it *grounds* the main network in where the damage actually is. |
| **SFT** | **S**patial **F**eature **T**ransform. How the mask gets injected into the backbone: the mask produces a per-pixel scale `γ` and shift `β`, applied as `γ·F + β`. It lets the mask say "pay attention *here*" without the backbone having to guess. |
| **Adaptive gate `G`** | A learned per-pixel dial deciding, for each pixel, how much of the restored output to use vs. how much of the original input to keep. `D = x̃·(1−G) + T·G`. |
| **Aux head** | A second small output tap partway up the decoder, trained to predict `x₀`. Costs one convolution and forces the network to internally represent the halfway state. |

### The attention mechanism (§1.2 — the hard part)

| Term | Plain meaning |
|---|---|
| **Attention** | A layer where every position looks at other positions and decides which ones matter, then mixes them accordingly. "What should I pay attention to?" |
| **Self-attention** | Attention where the image looks at itself (rather than at some other input). |
| **Head** | One independent copy of attention. 8 heads = 8 different "opinions" computed in parallel and concatenated. |
| **Q, K, V** (query, key, value) | The three roles every position plays. Loosely: **Q** = "what am I looking for", **K** = "what do I offer", **V** = "what I actually hand over". Match Q against K to decide how much V to take. |
| **Transposed attention** | Normally attention compares *pixels* to pixels — which is O(pixels²) and explodes on big images. Transposed (Restormer-style) attention compares *channels* to channels instead, which is cheap and independent of image size. |
| **Softmax** | Turns a row of raw scores into positive weights that sum to 1 — i.e. "distribute 100 % of your attention across these options". |
| **`softmax_1`** | Softmax with a `+1` added to the denominator, so the weights sum to *less* than 1. This lets a position attend to **nothing at all** and output zero, instead of being forced to spend a full unit of attention on whatever is least bad. |
| **DHSA** | **D**ynamic-range **H**istogram **S**elf-**A**ttention. The idea: sort pixels by brightness and let each pixel attend to *others of similar brightness anywhere in the image*, rather than to its spatial neighbours. Raindrops share a brightness signature regardless of where they sit, so this groups them together. |
| **Histogram / bin** | Sort all pixels by intensity, then chop that sorted list into equal groups. Each group is a "bin" of similar-brightness pixels. |
| **BHR / FHR** | Two ways of chopping the *same* sorted list. **B**in-wise takes every *n*-th element (spread out → long-range view); **F**requency-wise takes consecutive runs (clumped → fine-grained view). Their two attention results are multiplied together. |
| **`factor`** | How many bins. In the real Histoformer it is simply `num_heads` — **not** a separate setting, which is the mistake V17 fixed. |
| **Sort / unsort** | The sort reorders pixels by brightness so attention can work on the ordering. Afterwards you **must** put them back where they came from. Forgetting the unsort leaves the output scrambled relative to the input, and nothing errors. |
| **`scatter` / `gather`** | PyTorch operations for "pick these positions" (gather) and "put these back at these positions" (scatter). Scatter with the same index list is the exact inverse of gather. |
| **DGFF** | **D**ual-scale **G**ated **F**eed-**F**orward. The other half of the HTB: two convolutions of different reach (5×5 and a dilated 3×3), one used as a *gate* on the other. "Gated" = one branch multiplies the other, so it can suppress or pass signal per-pixel. |
| **Depthwise conv** | A convolution where each channel is filtered separately, never mixed. Far cheaper than a normal conv. |
| **Dilated conv** | A convolution with gaps between the sampled pixels, so a 3×3 filter sees a 5×5 area at 3×3 cost — more reach, same price. |
| **Pixel-shuffle / unshuffle** | Trade channels for resolution and back, with zero parameters. Shuffle: 4× fewer channels, 2× bigger picture. Used here to make the depthwise convs cheap. |
| **Mish** | An activation function (a smooth curve applied elementwise). Like ReLU but smooth. |
| **`temperature`** | A learnable multiplier on attention scores. High = attention becomes sharp/decisive, low = attention becomes soft/spread out. |

### Training

| Term | Plain meaning |
|---|---|
| **Stage 0 / 1 / 2 / 3** | Our training phases: warm up the mask branch, main training, fine-tune at higher resolution, then test-time tricks. |
| **Gate (Gate 0/1/2)** | A quality bar that must be cleared before spending more compute. Gate 1 = "≥ 26.5 dB or stop". |
| **Curriculum** | Deliberately training on small crops first and larger ones later — faster early, sharper late. |
| **Patch / crop** | A small square cut out of a training image (e.g. 128×128) so many fit in memory at once. |
| **Batch / micro-batch / accumulation** | How many images go through at once. If memory only allows 2 at a time but you want 16, run 8 micro-batches and add up the gradients before updating — "gradient accumulation". |
| **Gradient** | Which direction to nudge each parameter to reduce the error. Training = repeatedly following gradients. |
| **EMA** | **E**xponential **M**oving **A**verage. Keep a slowly-updated running average of the weights alongside the live ones. It is smoother and almost always scores better. **Our validation and both gates use the EMA copy.** |
| **Gradient checkpointing** | Don't store intermediate values during the forward pass; recompute them during the backward pass. Trades ~30 % more time for a large memory saving. |
| **AMP / bf16 / fp32** | Number precision. fp32 = full 32-bit; bf16 = half-size, ~2× faster and half the memory, slightly less precise. **AMP** automatically uses the cheap one where it is safe. Our sort is forced to fp32 because bf16 flattens too many distinct brightness values to sort meaningfully. |
| **Autocast** | The PyTorch switch that turns AMP on for a region of code. `autocast(enabled=False)` forces full precision. |
| **LR / cosine schedule / warm-up** | Learning rate = step size. Start small (warm-up), rise, then coast down along a cosine curve to a tiny value at the end. |
| **Overfit test** | Deliberately train on one single batch until the model memorises it. If it *can't*, the architecture is broken — the single most informative cheap test. |
| **Ablation** | Turn one component off, retrain, and see whether the score drops. The only honest way to know a component earns its place. |
| **Charbonnier / L1 / LoG / FFT / SSIM loss** | Different definitions of "how wrong is this output". L1 = average pixel error; Charbonnier = a smoothed L1 that tolerates outliers; LoG = error on *edges*; FFT = error in the frequency domain; SSIM = error in local contrast and structure. We use a weighted sum. |
| **Ramp** | Phasing a loss term in gradually instead of switching it on at full strength. |

### Scoring

| Term | Plain meaning |
|---|---|
| **PSNR** (dB) | Pixel-accuracy score. Higher is better; +1 dB is a solid improvement, and it is 70 % of what the leaderboard rewards. |
| **SSIM** | Structural similarity, 0–1. Cares about local contrast and pattern rather than exact pixel values. |
| **LPIPS** | "Does it *look* right to a human?", judged by a pretrained network. **Lower is better.** |
| **Y channel** | The brightness part of an image once colour is split off. The benchmark scores brightness only, so we must too. |
| **TTA** | **T**est-**T**ime **A**ugmentation. Run the same image flipped/rotated several ways, un-flip the outputs, average them. Costs inference time, gains a little accuracy. |
| **Transductive** | Fine-tuning on the *test* images themselves at test time. Legitimate for a benchmark, useless in a real car — hence reported as a separate row. |

---

## 0. Design rationale in one page

> **What this network does, in four sentences.** A photo taken through a rainy
> window has two things wrong with it at once: drops *covering* parts of the
> scene, and the lens being *out of focus*. Most designs would need two networks
> to undo two problems. Instead we run one network and hang a second, tiny output
> off its middle that is trained to produce the halfway image — drops gone, still
> blurry — which forces the network to solve the two problems in order, inside
> itself, for the price of one extra convolution. A separate small branch predicts
> *where* the drops are, and that map steers the main network so it works hardest
> in the damaged places.

### 0.1 The objective we are actually optimizing

The challenge reports state `Score = 10×PSNR + 10×SSIM − 5×LPIPS`, but that formula does not reproduce their own leaderboard. Fitting against the published table gives:

```
Score = PSNR(Y) + 10 × SSIM(Y) − 5 × LPIPS
```

| Team | PSNR | SSIM | LPIPS | Computed | Official |
|---|---|---|---|---|---|
| AIIA–Lab (1st) | 28.3392 | 0.8265 | 0.2732 | 35.2382 | 35.2378 ✓ |
| BUU_CV (3rd) | 28.1469 | 0.8222 | 0.2665 | 35.0364 | 35.0360 ✓ |
| Rain-SVNIT (14th) | 25.8245 | 0.7638 | 0.3623 | 31.6510 | 31.6514 ✓ |

**Marginal value of each metric:** +1 dB PSNR = **+1.00 pt** · +0.01 SSIM = +0.10 pt · −0.05 LPIPS = +0.25 pt.

Gap decomposition from rank 14 → rank 1 (3.586 pts total): **PSNR 2.515 pts (70%)**, SSIM 0.627 (17%), LPIPS 0.446 (12%).

**Every design decision below is ranked by PSNR-per-FLOP.** Perceptual terms are included but weighted as the 12% problem they are.

### 0.2 Five decisions and the evidence behind each

| Decision | Rationale |
|---|---|
| **Histoformer-class backbone at ~11 M, not Restormer at 26 M** | IIRLab took NTIRE 2025 3rd with stock Histoformer at **11.69 M / 12.62 GFLOPs**. Our 26.1 M Restormer pipeline scored lower. Smaller and better is available. |

> **V17 CORRECTION (14 Aug 2026).** "Stock Histoformer at 11.69 M" is not the
> published default. Measured directly from `sunshangquan/Histoformer`:
> its own default (`dim=48`, blocks `[4,6,6,8]`) is **29.868 M**. The ~11.7 M
> figure corresponds to **`dim=30` with FULL-width DGFF** (measured 11.786 M).
> DGRNet at width 36 with half-width DGFF is **10.13 M** — a different budget
> allocation, not that configuration. See `PROGRESS_LOG.md` § V17.
| **DGFF only — GDFN removed** | They occupy the same slot. DGFF (5×5 dw ∥ 3×3 dilated dw, Mish gate) is a strict superset of GDFN (3×3 dw, GELU gate). Running both duplicates ≈⅓ of block parameters for no new function. |
| **NAFBlock decoder** | DHSA's sort/gather is memory-bound and slow. Attention earns its cost in the encoder (identifying degradation); the decoder is reconstruction, where NAFBlocks are ~25 % cheaper in params and substantially faster in wall-clock. |
| **Mask grounding, not scene routing** | Scene-type routing is data-starved at 4,713 training triplets: Falconi 13/32, MMAIrider 13/17, Just JiT 15/17, DERNet 17/17 — and our own 2-expert version, 14/17. Five independent failures. A per-pixel degradation mask conditions on *where* the degradation is, using supervision the dataset already provides. |
| **No diffusion refiner** | Targets the 12 % slice (LPIPS) and reliably costs PSNR, which is 70 % of the gap. Net expected value ≈ 0 or negative. Deferred, not adopted. |

### 0.3 The one non-obvious idea in this design

**Deep supervision through the intermediate degradation state, at zero architectural cost.**

Raindrop Clarity provides triplets `(x̃, x₀, b₀)`:
- `x̃` — raindrop-degraded input
- `x₀` — raindrops removed, **background still defocused**
- `b₀` — clean, sharp background

The degradation composes as `x̃ = D_focus(D_occ(b₀))`. Rather than build two networks to invert the two operators (expensive, error-accumulating), we attach a **single 3×3 auxiliary head** at the penultimate decoder level predicting `x̂₀`, supervised against `x₀`. The final head predicts `b̂₀`.

This forces the network to internally represent "occlusion removed, defocus not yet inverted" — the operator decomposition — for the cost of one convolution (~1 k parameters).

For background-focused pairs `x₀ = b₀`, so the auxiliary target equals the final target and the network learns on its own that the second half should be near-identity for those samples. **No focus classifier, no routing, no threshold** — the data supplies the distinction.

---

## 1. Architecture

### 1.1 Top-level dataflow

```
                    x̃  (H × W × 3, raindrop input)
                    │
        ┌───────────┴────────────┐
        │                        │
        ▼                        ▼
  ┌───────────┐          ┌──────────────────────────────┐
  │ Grounding │          │      Restoration U-Net       │
  │  U-Net Φ_M│          │                              │
  │  (½ res)  │   M      │  Encoder: HTB (DHSA + DGFF)  │
  │           ├─────────►│    ├── SFT conditioning ×4   │
  │  ~0.45 M  │  mask    │  Latent: HTB (+ optional SSM)│
  └───────────┘          │  Decoder: NAFBlock           │
        │                │       │                      │
        │                │       ├──► aux head → x̂₀     │──► L_aux (vs x₀)
        │                │       ▼                      │
        │                │    final head → T            │
        │                └──────────┬───────────────────┘
        │                           │
        └────────────┬──────────────┘
                     ▼
            Adaptive Gate  G = σ(Conv([M, F_dec]))
                     │
                     ▼
        D = x̃ ⊙ (1 − G) + T ⊙ G          ──► L_main (vs b₀)
```

### 1.2 Restoration backbone

Four-level U-Net. **Reference configuration is IIRLab's proven Histoformer setup** (NTIRE 2025 report §4.3): `C = 36`, blocks `L = [4, 4, 6, 8]`, heads `= [1, 2, 4, 8]`, DGFF expansion `r = 2.667`.

| Level | Resolution | Channels | Encoder | Decoder |
|---|---|---|---|---|
| 1 | H × W | 36 | 4 × HTB | 4 × NAFBlock |
| 2 | H/2 × W/2 | 72 | 4 × HTB | 4 × NAFBlock |
| 3 | H/4 × W/4 | 144 | 6 × HTB | 6 × NAFBlock |
| Latent | H/8 × W/8 | 288 | 8 × HTB | — |

- **Input padding: reflect-pad to a multiple of 32**, not the usual `2^depth = 8`. DHSA partitions `HW` by a bin factor at every level, and at a multiple of 8 the latent lands on odd extents (129×193 → 136×200 → 17×25, `HW = 425`) where the division fails. At a multiple of 32 it holds at all four levels.

> **V17 CORRECTION (14 Aug 2026).** Two errors above, now fixed in code.
> **(a)** There is no free `B` / `bins` hyperparameter — upstream Histoformer has
> none; the bin factor **is** `num_heads`. The knob has been removed repo-wide.
> The requirement is `HW % num_heads == 0`; measured, pad=8 fails for factors
> 2, 4 and 8, pad=32 works for all — so the padding conclusion stands.
> **(b)** Upstream does not mask with `-inf`. It zero-pads the sequence and uses
> `softmax_1` = `exp(x) / (sum(exp(x)) + 1)`, which is finite on an all-zero row.
> The `softmax([-inf,…]) = NaN` path described here is not a path upstream has.
- **`torch.sort(..., stable=True)`, computed in fp32 with autocast disabled.** bf16 collapses a 147 k-element feature map to ~1.3 k distinct values (99.1 % tied), which destroys the intensity ordering DHSA is built on; and an unstable sort can return a different permutation when gradient checkpointing recomputes the forward, silently mismatching gradients to the forward pass. Everything downstream of the sort may stay in bf16.
- **Resampling:** pixel-unshuffle down, pixel-shuffle up (parameter-free, no checkerboard).
- **Skips:** concatenate + 1×1 conv to halve channels (Histoformer convention).
- **Crude skip-connection** from stage 2 onward (avgpool → pointwise → depthwise), per Histoformer — lets encoders focus on degradation residuals. *Implemented in `models/dgrnet.py::CrudeSkip`, injected at levels 2, 3 and latent (level 1 already sees the input through `intro`). 6.6 k params. The depthwise conv is zero-initialised, so the skip is an exact no-op at step 0 and opens within one optimizer step — same pattern as the gate.*

**Histogram Transformer Block (encoder + latent), unchanged from Histoformer:**
```
F ← F + DHSA(LN(F))
F ← F + DGFF(LN(F))
```
- **DHSA:** ~~dynamic-range convolution (split channels; horizontally then vertically sort one half; concat; 1×1 → 3×3 depthwise) followed by histogram self-attention with **BHR** (B bins of HW/B elements — global) and **FHR** (HW/B bins of B elements — local), combined as `A = A_B ⊙ A_F`.~~

> **V17 CORRECTION (14 Aug 2026) — this description was wrong in three ways and
> produced three implementation defects. Replaced by the verified version below.**
>
> The actual mechanism, confirmed numerically against `sunshangquan/Histoformer`
> (`tests/test_v17_reference_equivalence.py`, `max|Δ| ≤ 1.8e-07` at dim 36/144/288):
>
> 1. **Sort the first half of the channels spatially** — along `-2`, then `-1` —
>    keeping both permutations. There is **no separate dynamic-range
>    convolution**: the "1×1 → 3×3 depthwise" this text describes *is* the
>    `qkv` / `qkv_dwconv` pair. Reading it as a separate module built it twice,
>    at a cost of **853,488 params (7.77 %)**, now deleted.
> 2. **`qkv` → `chunk(5)`** (two Q-K pairs + V); sort V by intensity over the
>    flattened `HW`; gather Q1,K1,Q2,K2 with the *same* permutation.
> 3. **BHR reads `HW` as `(factor, hw)`, FHR as `(hw, factor)`** — strided vs
>    contiguous grouping of the *same* sorted sequence. In both, `factor` is
>    folded into the **channel** axis, giving one `(head_dim·factor)²` transposed
>    attention per head — **not** one attention per bin. There is **no free bin
>    count**: `factor` *is* `num_heads`.
> 4. Combine `A_B ⊙ A_F` ✅ (this part was right), unsort the intensity
>    permutation, `project_out`, then **undo the step-1 spatial sort**. Omitting
>    that last unsort leaves the attention output spatially permuted relative to
>    the tensor the block's residual adds it to — it raises no error and passes
>    every shape check.
> 5. The softmax is **`softmax_1`** = `exp(x) / (Σexp(x) + 1)`, which lets a row
>    attend to nothing. We compute it with the row max shifted out (exactly
>    equal, and finite at logit 100 where upstream returns `nan`).

**The same thing without the jargon.** DHSA's bet is that *raindrops look alike in
brightness even when they are nowhere near each other*, so it is more useful to
let a pixel consult other pixels of similar brightness than pixels that happen to
be next to it. So:

1. **Line the pixels up by brightness.** (Two sorts, one per axis, on half the
   channels.) Write down the original positions — you will need them at the end.
2. **Ask three questions of every pixel** (`Q`, `K`, `V`) using one 1×1 and one
   3×3 depthwise convolution. There is only *one* such pair; the spec used to
   describe it twice, and we built it twice, which is where 853,488 wasted
   parameters came from.
3. **Sort again, this time by `V`'s brightness**, and drag `Q` and `K` along in
   exactly the same order so everything stays lined up.
4. **Chop the sorted line into groups, twice, two different ways.** Once taking
   every *n*-th pixel (spread out — sees the whole image), once taking
   consecutive runs (clumped — sees fine detail). Run attention on each, then
   **multiply the two results together**: a pixel is only strongly affected where
   *both* views agree.
5. **Put everything back where it came from** — undo the brightness sort, then
   undo the two positional sorts from step 1. Skipping that last undo leaves the
   output shuffled relative to the input it gets added to. It throws no error and
   passes every shape test; it just quietly trains to a worse model. That is
   exactly the bug V17 caught.

**Why "one attention per head, not one per bin" matters.** We had read step 4 as
"run a separate small attention inside each brightness group". Upstream instead
folds the group index into the channel dimension and runs *one* larger attention
per head. Same inputs, different mixing — and only the second one is Histoformer.
- **DGFF:** `1×1 expand → pixel-shuffle → [5×5 dw ∥ 3×3 dilated dw] → Mish gate → unshuffle → 1×1 project`.

**Decoder block — NAFBlock**, standard (LayerNorm2d, 1×1 expand ×2, 3×3 depthwise, SimpleGate, SCA, 1×1 project; then LN, FFN ×2, SimpleGate, project; learnable `β`, `γ` residual scalars). We already have a verified implementation at `stage2_Refiner/models/nafnet_refiner.py`.

> **FLOP-constrained fallback:** if level-1 cost is prohibitive at full resolution, downgrade level-1 DGFF to 3×3 GDFN-style. The depthwise term scales as `HW·γCk²/2^l`, so the 5×5 overhead is largest at level 1 and halves every level down. Do not downgrade deeper levels — there it is nearly free.

### 1.3 Grounding branch Φ_M

A deliberately small U-Net predicting a soft raindrop-occupancy map `M ∈ [0,1]^{1×H×W}`.

- **Depth:** 3 levels, widths 16 / 32 / 64, 2 conv-BN-SiLU blocks per level. **≈0.47 M params.**
- **Body runs at ½ resolution**, then: **pixel-shuffle (learned) upsample → one full-resolution 3×3 refinement conv at 16 ch → 1×1 → sigmoid.**
- **Output:** sigmoid, full resolution.

> **Why not run the whole branch at full resolution.** Raindrops can be 2–5 px at the 720×480 test resolution, and bilinear upsampling of a ½-res mask smears them into blobs — which would corrupt both the level-1 SFT and the output gate at exactly the boundaries that matter. That concern is correct. But a 3-level 16/32/64 U-Net at *full* resolution costs ≈2.6 GFLOPs at 256² — **~20 % of the entire 13 GFLOP backbone**, not "negligible." Small parameter count ≠ small FLOPs when a network never downsamples; that is precisely why the main backbone downsamples immediately. The ½-res body + learned upsample + full-res refinement recovers boundary precision for **≈0.3 GFLOPs**.

**Supervision target — available for all 15,186 samples, not just the triplets:**
```
raw = ‖x̃ − x₀‖₁  over channels                       # [0, 3] range
S   = max( max(raw over the FULL image), MASK_FLOOR ) # cached per image, floored
m̃   = clamp( raw / S, 0, 1 )
```

> **`MASK_FLOOR = 0.25`, revised up from the 0.05 this section originally specified.** Measured over 40 crops of each kind: drop-free `0.0254–0.0318`, with drops `0.4983–2.2972` — a clean 15.7× empty gap. **0.05 sits inside the noise band** and maps worst-case noise to 0.64, which is precisely the hallucination target the floor exists to prevent; 0.25 maps it to 0.127 while leaving the faintest genuine drop (0.498) untouched. Rule: *floor = half the faintest genuine drop.* Defined once in `dgrnet/data/raindrop_clarity.py` and imported by the fixtures; re-derive on real data with `tools/measure_mask_floor.py` before Stage 0.

> **The floor and the full-image scope are both load-bearing — do not simplify to `raw / (max(raw) + 1e-6)`.**
>
> - **Crash path:** a random crop landing on a drop-free region gives `max(raw) ≈ 0`; dividing by it yields NaN and kills the run.
> - **Silent-poisoning path, which is worse:** real sensors mean `x̃ − x₀` is never exactly zero on a clean crop — it is noise at perhaps 0.004. An epsilon of `1e-6` does nothing to that, so the normalizer amplifies **pure sensor noise to full [0,1] range** and trains Φ_M to hallucinate raindrops in clean regions. The failure is invisible in the loss curve.
>
> A floor of 0.05 makes drop-free crops divide by 0.05 and produce a near-zero mask — the correct target. Computing `S` over the **full image** (cached at dataset-index time, not per-crop) keeps the mask scale consistent across crops drawn from the same frame.
For background-focused **pairs**, `x₀ = b₀`, so `x̃ − b₀` yields the same raindrop difference. For raindrop-focused **triplets**, using `x₀` (not `b₀`) is essential — it isolates the drops against an identically defocused background, whereas `x̃ − b₀` would entangle drop difference with defocus difference.

### 1.4 Mask conditioning (SFT)

Apply a Spatial Feature Transform conditioned on `M`:
**Do not build a per-level condition network from the scalar mask.** Instead **tap Φ_M's existing multi-scale decoder features** as a shared conditioning trunk, and give each injection point a single 1×1 head:

```
P_l  = Φ_M feature at the resolution of backbone level l     # 16 / 16 / 32 / 64 ch
γ_l, β_l = Conv1×1( P_l )                                     # → 2C, split into γ, β
F_l ← γ_l ⊙ F_l + β_l
```

| Backbone level | Resolution | C | Φ_M feature | 1×1 head |
|---|---|---|---|---|
| 1 | H | 36 | 16 (full-res refine) | 1.2 k |
| 2 | H/2 | 72 | 16 | 2.3 k |
| 3 | H/4 | 144 | 32 | 9.2 k |
| Latent | H/8 | 288 | 64 | 36.9 k |

**Total ≈ 64 k for all seven injection points (encoder + decoder).**

> ⚠️ **This replaces an earlier formulation — `Conv3×3(1→C) → LeakyReLU → Conv3×3(C→2C)` — that was claimed as "negligible, ~0.05 M" and actually costs 2.48 M.** The error: a 3×3 conv from `C` to `2C` is `18C²` parameters, not `2C²`. At the latent level (C = 288) that single layer is **1.49 M** — one SFT block larger than the entire grounding U-Net. Measured, not estimated: `tools/count_params.py` reproduces both figures.
>
> The shared-trunk form is better on three counts beyond cost: Φ_M's features carry strictly more information than the 1-channel mask it emits; the trunk is already nonlinear, so a single 1×1 head is non-degenerate (no stacked-linear-conv problem); and there is one conditioning pathway to debug instead of seven.

**Placement is a config flag with three settings — `enc` / `dec` / `both`. Default `both`; resolve empirically at build step 3.** The question is genuinely open and the cost of hedging is ~0.02 M parameters:

- **Case for decoder-side:** reconstruction happens in the upsampling path, and that is where spatial boundaries get forgotten. The literature leans this way — Miracle's semantic guidance sits at the encoder's end explicitly "to guide the decoder," and DGL_DeRainDrop's GSA guides the decoding process.
- **Case for encoder-side, specific to this architecture:** SFT before an HTB modulates features **before DHSA sorts them by intensity**, which changes which histogram bins pixels land in. That can help DHSA separate drop pixels from background pixels of similar brightness. This mechanism does not exist in a generic CNN and does not apply to decoder-side injection — so the usual "prior belongs in the decoder" heuristic does not transfer cleanly here.

### 1.5 Adaptive output gate — the piece that handles dual-focus

The obvious move is MSANet's mask-gated fusion, `D = x̃ ⊙ (1−M) + T ⊙ M`, which copies non-raindrop pixels straight through and protects them from over-restoration.

**That is correct for background-focused images and wrong for raindrop-focused ones.** In a raindrop-focused image the *entire background is defocused* — the "clean" pixels of `x̃` are not clean, they need deblurring. A hard mask gate would preserve the blur and destroy PSNR on 8,444 of 15,186 samples.

Fix: make the gate **learned and per-pixel**, seeded by the mask but free to open globally.
```
G = σ( Conv3×3( [ M , F_dec ] ) )                   # SINGLE conv. F_dec = final decoder features
D = x̃ ⊙ (1 − G) + T ⊙ G
```

**One convolution, not two.** A `Conv3×3(Conv3×3(·))` stack with no interleaved nonlinearity is mathematically a single 5×5 convolution — the extra layer buys parameters and FLOPs and no expressive power. A single 3×3 suffices here because both inputs already carry wide spatial context: `M` comes from a full U-Net, and `F_dec` from the entire backbone.

**Initialization:** zero the conv's **weights**, set its **bias to +0.4055**. Since `σ⁻¹(0.6) = ln(0.6/0.4) = 0.4055`, this gives `G = 0.60` exactly everywhere at step 0.

`∂L/∂W = ∂L/∂G · σ′(0.4055) · input`, and the concatenated input is non-zero, so the weights learn from the very first step while both the `x̃` path (0.40) and the `T` path (0.60) receive gradient. This is *why* the single-conv form matters: with two stacked convs and the second zeroed, `∂L/∂W₁ ∝ W₂ = 0`, so the first layer sits idle until W₂ moves off zero — recoverable within one step, but pointless when the layer is redundant anyway.

Do not approximate this by "setting the bias to roughly 0.6" — that yields `G = σ(0.6) = 0.646`, biasing the network toward the restored path before it has learned anything.

The network learns `G → M` for background-focused inputs (copy the sharp background, restore only the drops) and `G → 1` everywhere for raindrop-focused inputs (rebuild the whole frame). This resolves the focus dichotomy with **~20 k parameters and no classifier**.

### 1.6 Auxiliary decomposition head

At the **level-2 decoder output** (H/2 resolution), a single 3×3 conv → 3 channels → ×2 bilinear upsample → `x̂₀`. Supervised against `x₀`. ~1 k parameters.

### 1.7 Optional: Mamba branch — build last, ablate honestly

**Do not build this into v1.** Establish the baseline first.

If added: **latent level only** (H/8, 288 ch). Split channels 50/50 — 144 to DHSA, 144 to a 2D-selective-scan SSM block conditioned on `M↓₈` as an additive bias — then concat and fuse with 1×1.

- Latent level has the shortest sequence (cheapest scan) and the widest receptive-field demand (highest payoff).
- Halving DHSA width there cuts its cost by more than half (channel-attention terms scale as `C²`).
- **Honest caveat:** DHSA already provides global context across intensity bins. Mamba adds global context under a *spatial* scan order. The complementarity is plausible but unmeasured — RetinexDualV2 (NTIRE 2026, 4th) uses a Scale-Attentive Mamba branch but never ablates it.
- **Kill criterion: < +0.15 dB PSNR on validation → remove.**
- **Build blocker:** `mamba-ssm` selective-scan kernels generally require SM 7.0+ and do not build cleanly on Windows. On a Pascal P5000 (SM 6.1) this is a non-starter.

### 1.8 Budget

Measured with `tools/count_params.py` from real `nn.Module`s — **no component is calibrated or estimated**:

| Component | Params |
|---|---|
| Encoder, 14 × HTB | 1.601 M |
| Latent, 8 × HTB | 6.810 M |
| Decoder, 14 × NAFBlock | 1.095 M |
| Grounding U-Net Φ_M (+ full-res refine head) | 0.157 M |
| SFT conditioning, 7 × 1×1 head | 0.064 M |
| Adaptive gate | 334 |
| Auxiliary head | 1.9 k |
| Crude skips (levels 2, 3, latent) | 6.6 k |
| Skips, resamplers, intro/ending | 0.397 M |
| **Total** | **10,132,701 (10.13 M)** |
| *`ffn_full_width: true`* | *13,441,053 (+3.31 M)* |
| *+ optional latent Mamba* | *+0.9 M* |

**11.29 M is a CEILING, not a target.** V2 and spec §8 check 10 assert
`9 M ≤ total ≤ 11.29 M`. The former ±5 % band failed the model *for getting
smaller* when V17 deleted the duplicated dynamic-range conv (10.986 → 10.133 M).

> Two rounds of this table have now been wrong. Earlier drafts claimed 10.5 M with
> Φ_M at 0.47 M and SFT at 0.05 M — Φ_M was 3× smaller, SFT 50× larger. Then the
> 10.986 M version carried 853,488 params of a module the reference does not have.
> Both times the *total* looked plausible while the *composition* was wrong.
> **Re-run `count_params.py` after any structural change, and re-run V17 after any
> change to a block.**

**FLOPs: still unmeasured.** An earlier estimate of "~13–14 GFLOPs @ 256×256" was block-level arithmetic against a DHSA that has since been rewritten, so it is withdrawn rather than updated. Measure it at B1 alongside `profile_mem`. For scale: Histoformer at its *published default* (dim=48) is **29.868 M**, measured — not the 11.69 M this document cited (that is dim=30 with full-width DGFF, 11.786 M measured) · MSDT 16.6 M / 129.9 G (ranks 1–2, 2026) · **our previous pipeline 161.9 M actual** (26.1 M reported).

> These are estimates from block-level arithmetic. **Instantiate and print the real count before training** — the same class of error produced the 29.1 M-vs-161.9 M discrepancy in the manuscript.

---

## 2. Loss function

Static weights. Dynamic/uncertainty weighting is deliberately rejected: it adds tuning surface, and MMAIrider's uncertainty-NLL variant landed 13/17.

```
L = L_main + L_aux + L_mask
```

**φ₁ — fidelity (always on)**
```
L_char = mean( sqrt( (D − b₀)² + ε² ) ),          ε = 1e-3
L_log  = L_char( LoG(D), LoG(b₀) )
LoG(·) = Laplacian( GaussianBlur(·, k=3, σ=1.0) )
```
Laplacian, **not Sobel** — DPMformer uses Laplacian in the same slot, and it is isotropic where Sobel is axis-separable.

**Laplacian of Gaussian, not raw Laplacian.** The Laplacian is a second-order derivative and amplifies sensor noise, which nighttime Raindrop Clarity images carry in quantity. Two distinct failure modes follow:
1. The **target** `b₀` is noisy too, so `Lap(b₀)` contains amplified noise the network cannot predict. It minimizes expected error by smoothing — losing real detail to chase an irreducible residual.
2. More damaging: Laplacian response magnitude scales with local high-frequency energy, and nighttime glare produces far larger responses than daytime scenes. The edge term silently becomes a **day/night-imbalanced loss**, over-weighting exactly the domain where our metrics are already weakest.

A σ = 1.0 Gaussian pre-smooth isolates structural edges from sensor noise and costs one separable 3×3 convolution.

*Optional, only if logging shows persistent day/night imbalance in this term:* normalize per-sample by GT edge energy, `L_log / (‖LoG(b₀)‖₁ + δ)`. Adds a knob — do not enable pre-emptively.

**φ₂ — structure & spectrum (always on)**
```
L_ssim = 1 − MS-SSIM(D, b₀)
L_fft  = (1/K) Σ_k  ‖ FFT(D_k) − FFT(b₀_k) ‖₁          # K = 3 scales
```
A frequency term is now standard practice — present in NTIRE 2026 ranks 6, 7, 17 and NTIRE 2025's BUPT CAT and DualBranchDerainNet. Our current recipe has none.

**φ₃ — perception (ramped in, Stage 2 only)**
```
L_lpips = LPIPS_AlexNet(D, b₀)
L_corr  = 1 − Pearson(D, b₀)                            # Histoformer's correlation loss
```

> **Soft Dice on continuous targets — no thresholding.** An earlier draft binarised the target as `m̃ > 0.1`. That is unsafe: `m̃` is max-normalized per image, so a fixed cutoff means different physical things across images. A frame with one specular-bright drop difference compresses everything else toward zero and its real drops fall below the cutoff; a frame with dense uniform drops can push background noise above it. Soft Dice operates on continuous values, is differentiable throughout, and adapts to drop density with no cutoff. BCE is retained alongside it — Dice counteracts the foreground/background imbalance (drops are a small pixel fraction) that BCE alone handles poorly.

**Auxiliary**
```
L_aux  = L_char(x̂₀, x₀)
L_mask = BCE(M̂, m̃) + (1 − SoftDice(M̂, m̃))

SoftDice(M̂, m̃) = (2·Σ(M̂ ⊙ m̃) + ε) / (Σ M̂ + Σ m̃ + ε),   ε = 1.0
```

**Weights**

| Term | Weight | Active |
|---|---|---|
| `L_char` | 1.0 | always |
| `L_lap` | 0.05 | always |
| `L_ssim` | 0.10 | always |
| `L_fft` | 0.01 | always |
| `L_lpips` | 0.10 · λ_p(t) | Stage 2 |
| `L_corr` | 0.05 · λ_p(t) | Stage 2 |
| `L_aux` | 0.30 | always |
| `L_mask` | 0.10 (→0.02 after 30 k it.) | always |

**Perceptual ramp** — `λ_p(t) = 0` for the first 30 k Stage-2 iterations, then linear 0 → 1 over the next 20 k. Starting perceptual losses at step 0 degrades PSNR convergence; PolyRain and Just JiT both introduce them late, and PSNR is 70 % of our gap.

---

## 3. Training procedure

### Stage 0 — Grounding warm-up (~10 k iterations, ≈2 h)

Train `Φ_M` alone on `L_mask`. AdamW, LR 2e-4, batch 16, 128×128 crops.
Then unfreeze into joint training at **LR/10** relative to the backbone.

*Purpose: the SFT conditioning is worse than useless if `M` is noise during early backbone training.*

**Gate 0:** mask IoU ≥ 0.55 on validation at threshold 0.5. If not, fix the target normalization before proceeding.

### Stage 1 — Main pre-training (200 k iterations)

| Phase | Iterations | Patch | Micro-batch | Accum | Effective batch |
|---|---|---|---|---|---|
| 1a | 0 – 80 k | 128 | 8 | 2 | 16 |
| 1b | 80 k – 150 k | 192 | 4 | 2 | 8 |
| 1c | 150 k – 200 k | 256 | 2 | 4 | 8 |

> ⚠️ **Revised down from an earlier 384 px / batch 4 plan, which would OOM.** DHSA's sort/gather retains large intermediates (including int64 index tensors) for backward. The challenge reports settle this empirically: IIRLab trained Histoformer at **128×128, batch 6, on one RTX 3090**, and NCHU-CVLab's curriculum reached 288 px only at **mini-batch 1 per GPU across 4 GPUs**. 384 px @ batch 4 is ≈7× NCHU's per-GPU memory footprint.

- **Gradient checkpointing on every HTB** (`torch.utils.checkpoint`) — ~40 % VRAM reduction for ~20 % step-time cost. **Non-negotiable from phase 1b onward.** NAFBlock decoders do not need it.
- **Optimizer:** AdamW, β = (0.9, 0.999), weight decay 1e-4
- **LR:** 3e-4 → 1e-6, cosine annealing over the full 200 k
- **Precision:** bf16 AMP (Ampere+) or fp16 + GradScaler
- **EMA:** decay 0.999, updated every **optimizer** step, not every micro-batch
- **Grad clip:** max-norm 1.0, applied after accumulation
- **Loss:** φ₁ + φ₂ + auxiliary. **No perceptual terms.**
- **Data:** Raindrop Clarity train only — 4,713 triplets = 14,139 images. **No external data.**

> **UAV-Rain1k dropped.** It *is* a raindrop benchmark (Chang et al., CVPR 2024 — "raindrop removal from UAV aerial imagery"), not a rain-streak set, and its pairs would supervise both Φ_M (`m̃ = |x̃ − clean|`) and the aux head (treat as background-focused, `x₀ = b₀`). It is dropped on cost/benefit instead: **1,000 synthetic daytime aerial images against 14,139 real ground-level day+night ones — a 7 % increment from a different domain with zero night coverage.** AIIA-Lab reached 28.34 PSNR with no external data. Revisit only as a post-Gate-1 ablation.
- **Augmentation:** horizontal flip, vertical flip, 90° rotations. **No colour jitter, no brightness/contrast jitter** — illumination statistics are task-relevant signal here, not nuisance.
- **Sampling:** balanced across the four native categories (day/night × raindrop/background-focus) so the 4,906-vs-1,836 imbalance does not skew the gate.

**Gate 1 (at 200 k):** validation PSNR ≥ 26.5 dB with EMA weights, no TTA. Below that, the backbone is wrong and no amount of Stage 2/3 will recover 2.5 dB.

### Stage 2 — High-resolution fine-tuning (100 k iterations)

- **Patch:** **384 × 384 on 24 GB** (micro-batch 1, accumulate ×8) — or 448 × 448 on a 40/80 GB A100. Gradient checkpointing stays on.

> Revised down from 512 px. PolyRain's second phase ran 448 px on **8 × A100 (80 GB)**; NCHU needed batch 1 at 288 px on 3090-class cards. 512 px on a single 24 GB card is not reachable for this block type even at batch 1. If VRAM headroom appears after profiling, raise the patch size before raising the batch — large patches matter more than large batches for restoration.
- **LR:** `CosineAnnealingWarmRestarts`, `T_0 = 25 k`, `T_mult = 1`, 1e-4 → 1e-6 (4 restart cycles)
- **Loss:** φ₁ + φ₂ + φ₃ (ramped per §2) + auxiliary
- EMA continues; initialise from Stage 1 EMA weights

*Why restarts: the LR reset escapes the sharp minimum that a single cosine decay settles into, and the schedule is the same one PolyRain and PSU used successfully.*

**Gate 2:** validation PSNR ≥ 27.3 dB and LPIPS ≤ 0.30, no TTA.

### Stage 3 — Scene-level test-time adaptation

**This is the single highest-value stage.** NTIRE 2026 ranks 1–6 all use a variant; H3FC2Z documented **+0.84 score from fusion alone** (RDDM 31.72 → 32.56). Raindrop Clarity was captured on a **stationary pan-tilt platform**, so frames within a scene share a pixel-aligned background while raindrops move — median aggregation cancels the drops and preserves the background.

**Per scene `s`:**

1. **Inference ensemble** for each frame: 8-fold geometric self-ensemble (identity, h-flip, v-flip, transpose and combinations) × **multi-scale {1.0, 0.8, 1.2}**, realigned to native resolution.
   *Multi-scale fusion alone lifted stock Restormer to 31.9235 for NUDT-Deeplter — above our full pipeline at the same 26.1 M / 140 GFLOPs footprint.*
2. **Fuse per frame** with the **median**, not the mean. EntroVision found mean over-blurs where clear and blurry backgrounds coexist.
3. **Scene pseudo-GT:** `P_s = median over all frames of scene s`.
4. **Confidence guard — soft blend, never a hard switch.** Compute the per-pixel inter-frame variance `V`, Gaussian-smooth it (σ ≈ 2 px), then blend continuously:
   ```
   V_s  = GaussianBlur(V, σ=2)
   W    = exp( −V_s / τ_v )                    # W→1 where frames agree, W→0 where they disagree
   P_final = W ⊙ P_s + (1 − W) ⊙ per_frame_prediction
   ```
   This is raingod's "reliable clean regions" refinement — the difference between 2nd place and a smeared mess on dynamic scenes.

   **Two details that matter.** Thresholding `V` and hard-switching between `P_s` and the per-frame prediction stitches together two *different images* along a binary boundary, producing visible hard-edged seams around every moving object. And smoothing `V` before the exponential is equally necessary: a raw variance field is high-frequency, so an unsmoothed `W` trades hard seams for shimmer. `exp(−V_s/τ_v)` has the right limits — perfect agreement (`V→0`) trusts the fusion fully, strong disagreement falls back entirely to the single frame.
5. **Transductive fine-tune:** 300 steps per scene, LR 1e-5, `L_char` only, on `(x̃, P_s)` pairs from that scene. Fresh copy of the Stage-2 weights per scene — do not let scenes contaminate each other.
6. **Re-infer** with the adapted model, repeat the ensemble, final median fusion.

> ⚠️ Stage 3 trains at inference time. It is legitimate for benchmark scoring and **inadmissible for real deployment** (a moving vehicle has no scene-mate frames). Always record Stage-2 and Stage-3 numbers as separate rows — the delta is the value of the capture protocol, not of the model.

---

## 4. Implementation order

Build in this sequence; each step is independently verifiable and each has an exit.

| # | Step | Verify | Exit if |
|---|---|---|---|
| 1 | Histoformer backbone + NAFBlock decoder, φ₁ only, 128 px, 20 k it. | Trains stably; params printed and ≈10 M | params ≫ 12 M → config error |
| 2 | Add Φ_M + `L_mask` (Stage 0 warm-up) | Mask IoU ≥ 0.55 | target normalization wrong |
| 3 | Add SFT — run all three placements (`enc` / `dec` / `both`), 20 k it. @128 px each | ≥ +0.10 dB over step 1; pick the winner | no placement gains → drop SFT, keep Φ_M for the gate |
| 4 | Add adaptive gate | ≥ +0.15 dB, and inspect `G` maps: near-`M` on bg-focused, near-1 on rd-focused | if `G ≈ 1` everywhere, the gate is dead weight — remove |
| 5 | Add auxiliary head + `L_aux` | ≥ +0.10 dB | no gain → keep anyway if free (it is), but stop tuning it |
| 6 | Full loss φ₁+φ₂ | ≥ +0.20 dB from `L_fft` | — |
| 7 | **Full Stage 1** (200 k) | **Gate 1: ≥ 26.5 dB** | **below → stop, re-examine backbone** |
| 8 | Stage 2 (100 k @ 384 on 24 GB / 448 on A100) | **Gate 2: ≥ 27.3 dB, LPIPS ≤ 0.30** | — |
| 9 | Stage 3 TTA | ≥ +0.8 score | — |
| 10 | *Optional* latent Mamba | **≥ +0.15 dB or remove** | build fails on your GPU → skip, it is optional by design |

**Never skip step 7's gate.** 26.5 dB at Stage 1 is the checkpoint that tells you whether the remaining ~8 days of compute are worth spending.

---

## 5. Compute budget — read before committing

Reported budgets from teams running comparable or smaller workloads:

| Team | Hardware | Duration |
|---|---|---|
| PolyRain (2025) | 8 × A100 | 72 h, 300 k iterations |
| GU–day Mate (2026) | 8 × A100 | ~24 h, 120 epochs |
| MMAIrider (2026) | 1 × RTX 5090 | ~24 h, 300 epochs |
| Cidaut AI (2026) | 1 × RTX 4090 | ~4 days, 1000 epochs |
| NCHU–CVLab (2026) | 4 × RTX 3090 | 600 k iterations |

**Estimate for this spec:**

| Stage | Single RTX 4090 | Single A100 |
|---|---|---|
| Stage 0 | ~2 h | ~1 h |
| Stage 1 (200 k, curriculum, checkpointed) | ~4 days | ~2.5 days |
| Stage 2 (100 k @ 384/448, checkpointed) | ~4 days | ~2.5 days |
| Stage 3 (per-scene TTA) | ~8–12 h | ~5 h |
| **Total** | **~9 days** | **~5.5 days** |

*Revised upward from the original estimate: gradient checkpointing adds ~20 % step time, and the reduced micro-batches mean more optimizer steps per epoch. This is the cost of a schedule that actually fits in memory.*

**On the Quadro P5000 this is not viable.** Pascal, 16 GB, no tensor cores, ~9 TFLOPS FP32 — roughly 6–8× slower than a 4090 on mixed-precision transformer workloads, putting Stages 1–2 near two months. It also cannot compile Mamba kernels (SM 6.1 < SM 7.0).

**Minimum viable hardware: one RTX 4090 / A100 (24–40 GB) for ~10 days.** Rental cost at typical spot rates is roughly \$150–400 for the full run. Confirm this before step 7; everything up to step 6 can be prototyped at 128 px on modest hardware, and the whole plan should be abandoned or rescoped if the GPU does not materialise.

---

## 6. What was deliberately excluded

| Rejected | Reason |
|---|---|
| **GDFN alongside DGFF** | Same block slot; DGFF is a strict superset. Duplicates ≈⅓ of block params for no new function. |
| **Diffusion residual refiner** | Targets LPIPS = 12 % of the gap, and reliably costs PSNR = 70 % of the gap. Revisit only after Gate 2 is comfortably cleared. |
| **MoE / scene-type routing** | Data-starved at 4,713 triplets (~1,178 per expert with 4-way splitting) and no cross-domain gradient sharing. Five independent empirical failures on this exact split, ours included. |
| **Separate day / night experts** | Same reason, plus it doubles parameters. Illumination enters through DHSA's intensity binning, which is per-pixel and threshold-free. |
| **Dynamic / uncertainty loss weighting** | Extra tuning surface, no demonstrated gain (MMAIrider 13/17). |
| **Colour / brightness jitter** | Corrupts the illumination statistics that DHSA's histogram binning depends on. |
| **UAV-Rain1k (and external data generally)** | 1,000 synthetic daytime aerial images vs 14,139 real ground-level day+night — a 7 % increment from a different domain with no night coverage. Rank 1 used none. Post-Gate-1 ablation only. |
| **Raw Laplacian edge loss** | Second-order operator amplifies night sensor noise and makes the term day/night-imbalanced. Replaced by LoG (σ = 1.0). |
| **512 px training patches** | Not reachable at batch 1 on 24 GB with DHSA's sort/gather retention. Capped at 384 (24 GB) / 448 (A100). |
| **Mamba in the main path (v1)** | Unmeasured marginal value over DHSA's global context; hard build dependency. Isolated at the latent level with an explicit kill criterion. |

---

## 7. Reporting checklist

Record all of the following, separately:

- [ ] Actual parameter count from `sum(p.numel() for p in model.parameters())` — not an estimate
- [ ] GFLOPs at a **stated** input resolution (the challenge tables mix 256², 512² and 720×480, so their efficiency columns are not comparable across rows)
- [ ] Stage-2 results (single-image, no TTA) — the honest restoration number
- [ ] Stage-2 + geometric/multi-scale ensemble
- [ ] Stage-3 + scene fusion — **flagged as requiring same-scene frames**
- [ ] Per-category breakdown: day/night × raindrop-focused/background-focused
- [ ] Wall-clock inference per 720 × 480 image, and the GPU it was measured on

---

## 8. Numerical-safety checklist

Verify each of these in the first 100 training steps. Every one is a silent failure — none raises an exception on its own.

| # | Check | Expected | Failure signature |
|---|---|---|---|
| 1 | No two convolutions stacked without an interleaved nonlinearity | SFT has LeakyReLU(0.2); gate is a single conv | Wasted params, redundant 5×5 |
| 2 | Gate output at step 0 | `G = 0.600 ± 0.001` everywhere | `0.646` ⇒ bias set to 0.6 instead of 0.4055 |
| 3 | Gate conv weight grad at step 1 | non-zero | zero ⇒ input to the gate is dead |
| 4 | `S` (mask normalizer) over a drop-free crop | clamps to the 0.05 floor | mask saturates to noise ⇒ Φ_M hallucinates drops |
| 5 | `m̃` histogram over a full epoch | bimodal, background mass near 0 | uniform ⇒ normalization is amplifying noise |
| 6 | `L_log` mean, day batches vs night batches | within ~2× of each other | night ≫ day ⇒ Gaussian pre-smooth missing or σ too small |
| 7 | Per-term loss magnitudes, logged separately | same order of magnitude after weighting | one term dominating ⇒ re-check weights before blaming the architecture |
| 8 | EMA updates | once per **optimizer** step | once per micro-batch ⇒ effective decay is wrong by the accumulation factor |
| 9 | Peak VRAM at each curriculum phase | headroom at phase 1c | OOM ⇒ checkpointing not applied to HTBs |
| 10 | Printed parameter count | ≈11.29 M | any large deviation ⇒ config error, fix before spending compute |
| 11 | DHSA permutation index `d`, 20 identical forwards | bit-identical every time | drift ⇒ `stable=True` missing, or the sort leaked into autocast |
| 12 | dtype at the sort | fp32 even under AMP | bf16 ⇒ 99 % of values tie, intensity binning is meaningless |
| 13 | `HW % B` at all four levels | 0 | non-zero ⇒ input padded to 8 instead of 32 |
| 14 | SFT `γ` vs `F_l` spatial dims | exactly equal, no interpolation in the path | mismatch ⇒ fix the input padding, never add an interpolate |
