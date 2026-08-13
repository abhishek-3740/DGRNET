# DGRNet

**Degradation-Grounded Restoration Network** — day/night raindrop removal for the
Raindrop Clarity / NTIRE benchmark.

**10,986,189 parameters** (10.99 M) — 2.4× smaller than the 26.1 M Restormer it
replaces, 14.7× smaller than the 161.9 M NTIRE 2026 pipeline.

> **Status:** architecture and training scripts complete and CPU-verified
> (11/11 suites, 307 checks, 0 failures). **Blocked on GPU** for actual training.
> Nothing here is evidence of restoration quality yet — that needs Gate 1.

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

python -m dgrnet.train.stage1_pretrain --stage 0 # grounding warm-up   ~10 k it.
python -m dgrnet.train.stage1_pretrain --stage 1 # pre-training       200 k it.
python -m dgrnet.train.stage1_pretrain --stage 2 # fine-tuning        100 k it.
```

Training gates — do not skip them:

| Stage | Gate |
|---|---|
| 0 — grounding warm-up | mask IoU ≥ 0.55 |
| 1 — pre-training, 128→192→256 px | **PSNR ≥ 26.5 dB** (EMA, no TTA) |
| 2 — fine-tuning @ 384 px | PSNR ≥ 27.3 dB, LPIPS ≤ 0.30 |
| 3 — scene-level TTA | ≥ +0.8 score |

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
├── infer/       ensemble.py · stage3_scene.py
├── eval/        metrics.py     Score = PSNR + 10·SSIM − 5·LPIPS
├── tools/       count_params · safety_checks · profile_mem · measure_mask_floor
└── configs/     dgrnet_base.yaml
tests/           V1–V15 ladder + real-data micro-verification + Phase B dry-runs
```

## Non-obvious invariants

Each of these is a silent failure — none raises on its own. They are enforced by
assertions or structure, not by care, and `tools/safety_checks.py` re-checks all
14.

- **Input is padded to a multiple of 32, not 8.** DHSA splits `HW` into equal
  bins at every level; at a multiple of 8 no bin count divides evenly at the
  latent level. At 32, `bins ∈ {4,8,16}` all work, so sequence padding — and the
  `softmax([-inf,…]) = NaN` it drags in — cannot arise.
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

## Documents

- [`ARCHITECTURE_SPEC.md`](./ARCHITECTURE_SPEC.md) — architecture, losses, training
  procedure, and what was deliberately excluded
- [`IMPLEMENTATION_PLAN.md`](./IMPLEMENTATION_PLAN.md) — build order and the
  verification ladder
- [`PROGRESS_LOG.md`](./PROGRESS_LOG.md) — what was built, what broke, measured
  numbers, and the carry-over list
