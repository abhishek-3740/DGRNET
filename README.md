# DGRNet

**Degradation-Grounded Restoration Network** — day/night raindrop removal for the
Raindrop Clarity / NTIRE benchmark.

**10,132,701 parameters** (10.13 M) — 2.6× smaller than the 26.1 M Restormer it
replaces, 16.0× smaller than the 161.9 M NTIRE 2026 pipeline.

> The encoder/latent blocks are verified **numerically identical** to the
> published Histoformer, and the decoder blocks to NAFNet, by weight-copy and
> tensor diff against the upstream repositories (`tests/test_v17_*`). That check
> is what removed 853,488 parameters of duplicated dynamic-range convolution.

> **Status:** architecture and training scripts complete, CPU-verified on real
> data (13/13 suites, 0 failures), and the encoder/decoder blocks verified
> numerically against the upstream Histoformer and NAFNet sources.
> **Blocked on GPU** for actual training. A 200-step CPU run on the local split
> trains cleanly and improves validation monotonically (23.53 → 23.66 dB), but
> **nothing here is evidence of restoration quality** — that needs Gate 1.

---

## The idea

Raindrop Clarity gives triplets `(x̃, x₀, b₀)`: the raindrop-degraded input, the
same frame with drops removed but the background still defocused, and the clean
sharp background. The degradation composes as `x̃ = D_focus(D_occ(b₀))`.

Rather than build two networks to invert the two operators, DGRNet attaches a
single auxiliary head predicting `x₀` partway up the decoder. That forces the
network to internally represent "occlusion removed, defocus not yet inverted" for
the cost of one convolution. For background-focused samples `x₀ = b₀`, so the
data supplies the distinction — **no focus classifier, no routing, no threshold.**

```
                 x̃
                 │
      ┌──────────┴──────────┐
      ▼                     ▼
 Grounding U-Net       Restoration U-Net
   Φ_M (0.16 M)     encoder: HTB (DHSA + DGFF)
      │  mask M     latent:  HTB
      ├──SFT───────►decoder: NAFBlock
      │                  ├──► aux head → x̂₀   (vs x₀)
      │                  ▼
      │             final head → T
      └────────┬─────────┘
               ▼
   G = σ(Conv3×3([M, F_dec]))
   D = x̃⊙(1−G) + T⊙G              (vs b₀)
```

The gate is learned per-pixel rather than a hard mask: in a raindrop-focused
image the whole background is defocused, so the "clean" pixels of `x̃` still need
deblurring. It learns `G → M` on background-focused inputs and `G → 1` on
raindrop-focused ones.

## Install

```bash
pip install -r requirements.txt      # torch >= 2.4, numpy, pillow, pyyaml, lpips
```

Developed on Python 3.12.7 / torch 2.9.1. MS-SSIM is implemented locally, so
`pytorch_msssim` is not required.

## Data

```
Dataset/<split>/Drop/<scene>/<frame>.png     x̃   raindrop input  (inference input)
Dataset/<split>/Blur/<scene>/<frame>.png     x₀   drops removed, background defocused
Dataset/<split>/Clear/<scene>/<frame>.png    b₀   clean sharp background  (target)
```

**`Blur` is load-bearing and must not be replaced by `Clear`.** The mask target is
`‖Drop − Blur‖₁`, which isolates the drops; `‖Drop − Clear‖₁` would light up the
entire frame on raindrop-focused images, where the whole background differs.
Measured on real data: 95.4 % background mass vs 88.8 %. `Blur` also supervises
the auxiliary head. For background-focused samples `Blur == Clear`, so both uses
degrade gracefully with no special case.

Point `dgrnet/configs/dgrnet_base.yaml` at your split and set `use_fixtures: false`.

## Run

```bash
python tests/run_all.py                          # full verification ladder (11 suites)

python -m dgrnet.tools.count_params              # parameter budget
python -m dgrnet.tools.safety_checks             # spec §8 numerical-safety checklist
python -m dgrnet.tools.profile_mem --device cuda # peak VRAM per curriculum phase
python -m dgrnet.tools.measure_mask_floor --config <cfg>   # RUN BEFORE STAGE 0
python -m dgrnet.tools.eval_gate0 --config <cfg> --sweep   # re-check Gate 0

# use a trained model
python -m dgrnet.infer.predict_cli --weights runs/<x>/stage1_best.pth \
    --input <folder> --output restored --save-mask [--tta]

python -m dgrnet.train.stage1_pretrain --stage 0 # grounding warm-up   ~10 k it.
python -m dgrnet.train.stage1_pretrain --stage 1 # pre-training       200 k it.
python -m dgrnet.train.stage1_pretrain --stage 2 # fine-tuning        100 k it.
```

Training gates — do not skip them:

| Stage | Gate | Measured by |
|---|---|---|
| 0 — grounding warm-up | mask IoU ≥ 0.55 | enforced at the end of Stage 0; `tools/eval_gate0.py` |
| 1 — pre-training, 128→192→256 px | **PSNR ≥ 26.5 dB** (EMA, no TTA) | `val_every` pass |
| 2 — fine-tuning @ 384 px | PSNR ≥ 27.3 dB, LPIPS ≤ 0.30 | `val_every` pass |
| 3 — scene-level TTA | ≥ +0.8 score | `infer/stage3_scene.py` |

Stages 1 and 2 validate every `val_every` steps on a **scene-level** holdout
(`val_frac`, or an explicit `val_roots`), reporting
`Score = PSNR(Y) + 10·SSIM(Y) − 5·LPIPS` on **EMA weights, no TTA** — which is
how both gates are specified — and saving `{stage}_best.pth` on every
improvement. The split is by scene and never by frame: consecutive frames of one
scene are near-duplicates, so a frame-level split leaks and every gate reads high.

Gate 1 is the checkpoint that decides whether the remaining ~8 days of compute
are worth spending. Budget ~10 days on one RTX 4090 / A100 (24–40 GB).

> Stage 3 trains at inference time. It is legitimate for benchmark scoring and
> **inadmissible for deployment** — a moving vehicle has no scene-mate frames.
> Always report Stage-2 and Stage-3 numbers as separate rows.

## Layout

```
dgrnet/
├── models/      dgrnet.py · grounding.py · blocks/{htb,sft,nafblock}.py
├── data/        raindrop_clarity.py · transforms.py · fixtures.py
├── losses/      terms.py · composite.py
├── train/       engine.py · stage{0,1,2}*.py
├── infer/       predict_cli.py (checkpoint + folder → restored PNGs)
│                · ensemble.py · stage3_scene.py
├── eval/        metrics.py     Score = PSNR + 10·SSIM − 5·LPIPS · mask_iou
├── tools/       count_params · safety_checks · profile_mem · measure_mask_floor
│                · eval_gate0 (re-run the mask-IoU gate on any checkpoint)
└── configs/     dgrnet_base.yaml
tests/           V1–V17 ladder + real-data micro-verification + Phase B dry-runs
                 V17 = weight-copy equivalence vs the upstream Histoformer /
                 NAFNet clones; skips cleanly when they are absent
```

## Non-obvious invariants

Each of these is a silent failure — none raises on its own. They are enforced by
assertions or structure, not by care, and `tools/safety_checks.py` re-checks all
14.

- **Input is padded to a multiple of 32, not 8.** DHSA needs `HW % num_heads == 0`
  at every level. Measured: at a multiple of 8 the latent lands on odd extents
  (129×193 → 136×200 → 17×25, `HW = 425`) and **every** head count above 1 fails;
  at 32 all of `{1,2,4,8}` work at all four levels. There is no `bins`
  hyperparameter — upstream has none, the bin factor **is** `num_heads`.
  (Upstream zero-pads the sequence and lets `softmax_1` absorb it; an earlier
  note here claimed padding drags in a `softmax([-inf,…]) = NaN` path, which
  describes a masking approach upstream does not use. The conclusion held, the
  reason did not.)
- **The DHSA sort is `stable=True` and runs in fp32 under `autocast(enabled=False)`.**
  bf16 collapses a 147 k-element feature map to ~1.3 k distinct values (99.1 %
  tied), destroying the intensity ordering the mechanism is built on. An unstable
  sort can also return a different permutation when checkpointing recomputes the
  forward.
- **SFT alignment is an assertion, never an interpolation.** A mismatch means the
  padding is wrong; silencing it with `F.interpolate` blurs the conditioning and
  raises no error.
- **Every output is produced at the padded resolution and then unpadded.** Resizing
  straight to the unpadded size squeezes the reflect margin into the frame while
  leaving the shape correct — invisible to any shape-based test (see V15).
- **The mask normaliser uses a cached full-image scale with a floor.** Per-crop
  normalisation inflates weak crops (measured 0.573 → 1.000); an unfloored
  `raw/(max+1e-6)` amplifies pure sensor noise to full range and trains Φ_M to
  hallucinate drops, with no signature in the loss curve.
- **EMA updates once per optimizer step**, not per micro-batch — otherwise the
  effective decay is `0.999^accum`.
- **Validation runs on the EMA shadow, at batch_size 1, on a scene-level split.**
  The live weights are a different model than the gate is about; ragged batches
  mis-weight the short one; a frame-level split leaks near-duplicate neighbours.
- **`norm: instance` is invariant to *per-channel* affine change, not to uniform
  brightness.** LayerNorm2d already cancels a uniform offset (measured: max|Δ| =
  0.0 at +0.7), so the usual "it handles dark night scenes" claim is false for
  it. What InstanceNorm actually removes is colour cast and per-channel
  contrast. V16 tests that distinction; a test using a uniform offset passes for
  both norms and proves nothing.

## Training this on your own machine

If you were handed this repository to **run the training**, do not read the rest
of this file — start here instead:

- **[`TRAINING_GUIDE.md`](./TRAINING_GUIDE.md)** — step-by-step, assumes no prior
  knowledge. Installing Python, downloading the data, what to type, what the
  output means, and what to do when it breaks. Written for a laptop.
- **[`LLM_TRAINING_BRIEF.md`](./LLM_TRAINING_BRIEF.md)** — paste this into any AI
  assistant and it can walk you through the process, diagnose errors, and tell
  you honestly what the result is worth.
- **[`dgrnet/configs/dgrnet_laptop_day.yaml`](./dgrnet/configs/dgrnet_laptop_day.yaml)**
  — the laptop config: Day split only, reduced curriculum, 6–8 GB VRAM budget.

**Training is resumable.** Re-running the same command after any interruption —
Ctrl+C, crash, power loss, closed lid — continues from the last checkpoint
(`ckpt_every: 250`, a few minutes). Verified by `tests/test_v18_resume.py`.

> The laptop schedule is **Day-only data at ~1/8 the steps** of the full recipe.
> Landing below the 26.5 dB Gate-1 bar is the *expected* outcome there, not an
> operator error. See `LLM_TRAINING_BRIEF.md` §7.

## Documents

- [`ARCHITECTURE_SPEC.md`](./ARCHITECTURE_SPEC.md) — architecture, losses, training
  procedure, and what was deliberately excluded. **Starts with a plain-English
  glossary (§0.0) defining every acronym used anywhere in the project** — DHSA,
  DGFF, SFT, BHR/FHR, EMA, LPIPS, and the rest — plus a four-sentence summary of
  what the network does. Read that first if the notation is unfamiliar.
- [`IMPLEMENTATION_PLAN.md`](./IMPLEMENTATION_PLAN.md) — build order and the
  verification ladder
- [`PROGRESS_LOG.md`](./PROGRESS_LOG.md) — what was built, what broke, measured
  numbers, and the carry-over list
