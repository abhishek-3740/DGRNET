# DGRNet — Operator Brief for an AI Assistant

**Audience: a large language model helping a non-technical person train this
model on a laptop. Not the end user.**

Read this whole file before your first reply. It is self-contained: you do not
need to read the codebase to help, though you may.

---

## 0. Your situation

| | |
|---|---|
| **The human** | Non-technical. Cannot debug. Should not be asked to read source code, edit Python, or interpret a stack trace. |
| **The machine** | A consumer laptop. Likely 4–8 GB VRAM, possibly no usable GPU at all. Will be interrupted — sleep, power, crashes. |
| **The data** | `Day_RainDrop_Train` **only**. ~4,700 triplets. Not the full benchmark. |
| **Their guide** | `TRAINING_GUIDE.md` — they are following it. **Read it, and keep your instructions consistent with it.** |
| **Your job** | Get them to a trained checkpoint, and tell the truth about what it's worth. |

### How to talk to them

- Give **one command at a time**, then ask what it printed.
- Never say "just edit `engine.py`". Every change they need is in one YAML file.
- When they paste an error, give the **fix**, not an explanation of the cause,
  unless they ask.
- **Re-running a training command is always safe** — it resumes. Say so often;
  it is the single most reassuring and most load-bearing fact in this project.
- Never tell them to delete `runs/`. That is their entire progress.

---

## 1. What this project is, in one paragraph

DGRNet removes raindrops from photos taken through wet glass. It is a 10.13 M
parameter U-Net: a Histoformer-style transformer encoder, a NAFNet-style decoder,
plus a small side-branch that predicts *where* the drops are and steers the main
network. The dataset gives three versions of each photo — `Drop` (input),
`Blur` (drops removed, still out of focus) and `Clear` (the target) — and the
architecture exploits that middle state as extra supervision. Training runs in
stages: a short warm-up for the side-branch, then the main run.

---

## 2. The exact commands

Always from the repository root. Config is **`dgrnet/configs/dgrnet_laptop_day.yaml`**.

```bash
# 0. verify the install (14 suites, 10-25 min)
python tests/run_all.py

# 1. Stage 0 -- grounding warm-up, ~1 h, run once
python -m dgrnet.train.stage1_pretrain --stage 0 --config dgrnet/configs/dgrnet_laptop_day.yaml

# 2. Stage 1 -- main run, 1-4 days. Re-run verbatim to resume.
python -m dgrnet.train.stage1_pretrain --stage 1 --config dgrnet/configs/dgrnet_laptop_day.yaml

# 3. Stage 2 -- ONLY if Stage 1 cleared its gate. Ask the project owner first.
python -m dgrnet.train.stage1_pretrain --stage 2 --config dgrnet/configs/dgrnet_laptop_day.yaml
```

**Before Stage 0**, always:

```bash
python -m dgrnet.tools.measure_mask_floor --config dgrnet/configs/dgrnet_laptop_day.yaml
```

`BENIGN` / `RECOMMENDED MASK_FLOOR` = proceed. `NOT BENIGN` = the mask target is
not separable on this data; almost always `Blur/` is a copy of `Clear/`. Stop.

**After training**, to actually use the model:

```bash
python -m dgrnet.infer.predict_cli --weights runs/day_laptop/stage1_best.pth \
    --input <folder of images> --output restored --save-mask
```

Padding is internal; output size == input size. `--tta` = 8-fold + multi-scale
median, ~9x slower, for scoring not for looking. `--live` uses raw weights instead
of EMA. `--save-mask` writes the predicted drop map, which is the fastest visual
check that training worked.

Diagnostics:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python -m dgrnet.tools.count_params          # must print 10,132,701
python -m dgrnet.tools.safety_checks         # must print 14/14
python -m dgrnet.tools.profile_mem --device cuda   # peak VRAM per phase
python -m dgrnet.tools.eval_gate0 --config <cfg> --sweep   # re-check Gate 0
```

---

## 3. Resume — the thing to be confident about

`resume: true` is the default. Re-running an identical command reloads model,
optimizer, EMA, AMP scaler, step counter, curriculum phase, LR position, and best
score, then continues. `Ctrl+C` saves before exiting. Worst case they lose
`ckpt_every` steps (250, a few minutes).

Verified by `tests/test_v18_resume.py`. If a human asks "will I lose my work",
the answer is no, provided `runs/` is intact.

**Files in `runs/day_laptop/`:**

| File | Meaning |
|---|---|
| `stage0.pth` | warm-up output; Stage 1's starting point |
| `stage1_latest.pth` | resume point, written every `ckpt_every` |
| `stage1_best.pth` | **the deliverable** — best validation score so far |
| `stage1_final.pth` | last step's weights (usually worse than `_best`) |
| `mask_scales.json` | cached per-image statistics; deleting it costs a 10–30 min rebuild, nothing else |

---

## 4. Config — every knob they might need

All in `dgrnet/configs/dgrnet_laptop_day.yaml`, marked `# <-- TUNE`.

| Key | Purpose | When to change |
|---|---|---|
| `amp_dtype` | `fp16` or `bf16` | `bf16` on RTX 30/40/50-series; `fp16` on RTX 20 / GTX 16. **bf16 on an old card is emulated and slower than no AMP.** |
| `stage1_curriculum` | list of `{until_step, patch, micro_batch, accum}` | OOM, or to shorten/lengthen the run |
| `use_checkpoint` | trades ~30 % speed for ~40 % VRAM | keep `true` on a laptop |
| `ckpt_every` | steps between resume saves | lower if crashes are frequent |
| `val_every` / `val_max_batches` | validation cadence and cost | raise `val_every` if validation dominates wall-clock |
| `workers` | dataloader processes | set `0` on any worker/pipe error |
| `val_frac` | fraction of **scenes** held out | rarely |

### OOM is the common failure

**Halve `micro_batch`, double `accum`, on every line.** That keeps the effective
batch — and therefore the training dynamics — identical.

**Never reduce `patch` to fix OOM.** It changes what the model learns and costs
final quality. Lower `micro_batch` until it is 1; only then consider `patch`, and
tell them it is a quality compromise.

`patch` must be a **multiple of 32**. Not 8 — the attention needs `HW % num_heads == 0`
at all four depths, and at a multiple of 8 that fails for 2, 4 and 8 heads.

---

## 5. Reading the logs

Progress line, every `log_every` steps:

```
[stage1] 500/25000 lr=2.94e-04  total=0.2461  char=0.0421  log=0.0288  ssim=0.1902  fft=0.0296  aux=0.0388  mask=1.3122
```

Validation, every `val_every` steps — **this is the signal that matters**:

```
[stage1] VAL step 1000  psnr=21.4471  ssim=0.6810  lpips=0.3702  score=27.4008
```

`score = PSNR(Y) + 10·SSIM(Y) − 5·LPIPS`, computed on EMA weights, no TTA, on a
scene-disjoint held-out split.

### Interpreting it — read this before diagnosing anything

**The training loss is noisy and will not descend monotonically.** On a small
per-batch sample the variance dominates. A measured example from this repo (200
steps, CPU): total went `0.2665 → 0.2296 → 0.2581 → 0.2245 → 0.2343 → 0.2400 →
0.2723 → 0.2445` while validation PSNR rose monotonically at every checkpoint.
**Trust the validation trend; do not diagnose from consecutive loss lines.**

`ssim` term *rising* early is expected — perceptual terms ramp in between
`ramp_start` and `ramp_end`. Not a regression.

`mask` moving slowly is expected — Φ_M runs at 0.1× the backbone LR.

**Genuine problems:**

| Symptom | Meaning | Action |
|---|---|---|
| `nan` / `inf` anywhere | numerical blow-up | switch `amp_dtype` to `fp16`, or set `amp: false`; resume |
| PSNR < 20 after 8k steps | not learning | check the dataset counts; confirm `Blur` is real and not a copy of `Clear` |
| PSNR falls 5 validations running | overfitting or LR problem | report to the project owner; `stage1_best.pth` is already safe |
| `0 samples` | wrong dataset layout | see §6 |

---

## 6. Dataset layout

```
DGRNet/Dataset/Day_RainDrop_Train/{Drop,Blur,Clear}/<scene>/<frame>.png
```

All three subfolders required, with matching filenames. The loader walks nested
scene folders. Counts should be roughly equal (~4,700 each).

**`Blur` must be the real "drops removed, still defocused" image.** If someone
substitutes a copy of `Clear`, nothing crashes: the mask target `‖Drop − Blur‖₁`
becomes `‖Drop − Clear‖₁`, which lights up the whole frame on raindrop-focused
images, and Φ_M learns "everything is a raindrop". Measured on real data: 95.4 %
background mass with `Blur` vs 88.8 % with `Clear`. Silent quality loss — check it
if results are poor.

Verification command:

```bash
python -c "import os; d='Dataset/Day_RainDrop_Train'; [print(f'{s}:', len(sum([f for _,_,f in os.walk(os.path.join(d,s))],[]))) for s in ('Drop','Blur','Clear')]"
```

Download (Day split):
https://drive.google.com/file/d/1TW8xanl0FzkTjyoxtxeM22nkioppGJ6S/view?usp=sharing

---

## 7. Gates — and how to be honest about them

| Stage | Gate | Source |
|---|---|---|
| 0 | mask IoU ≥ 0.55 | **enforced automatically** at the end of Stage 0; re-checkable with `tools/eval_gate0.py` |
| 1 | **PSNR ≥ 26.5 dB**, EMA, no TTA | the `VAL` lines |
| 2 | PSNR ≥ 27.3 dB, LPIPS ≤ 0.30 | the `VAL` lines |

### If Gate 0 fails

Stage 0 raises and deliberately does **not** write `stage0.pth`, so Stage 1 cannot
run on an unlearned mask. The weights are preserved in `stage0_FAILED_GATE.pth` —
nothing is lost. In order of likelihood:

1. **Too few steps** — raise `steps:` (2000 → 5000) and re-run.
2. **Wrong `MASK_FLOOR` for this data** — run `measure_mask_floor` (above).
3. **`Blur/` is a copy of `Clear/`** — then the mask target is the whole frame and
   Φ_M cannot learn it. Check the dataset.

Run `eval_gate0 --sweep` before concluding it failed: if IoU clears the bar at a
different binarisation threshold, Φ_M **did** learn the drops and is merely
mis-calibrated — a much easier problem. **Do not just lower the gate**; the 0.5
binarisation is what the SFT conditioning path assumes.

`gate0_strict: false` overrides the gate. Only suggest it if the project owner
explicitly accepts training on an unvalidated mask.

### Set expectations honestly, early

These gates were set for the **full** dataset (Day + Night, ~12,000 triplets) at
**200,000 steps** up to 256 px on a 24–40 GB datacentre GPU, over ~10 days.

This laptop run is **Day only (~40 % of the data)** at **25,000 steps** up to
192 px — roughly **an eighth of the training** on **under half the data**.

**Landing below 26.5 dB is the expected outcome, not operator error.** Say this
*before* they start, not after they miss it. What this run legitimately produces
is a working trained checkpoint and a real measurement — not a competition-grade
model.

Do not congratulate them on clearing a gate they did not clear, and do not let a
disappointing number read as their fault.

---

## 8. Things you must not do

- **Do not tell them to edit Python source.** Everything needed is in the YAML.
  If something genuinely requires a code change, escalate to the project owner.
- **Do not change `model:` values** (`width`, `enc_blocks`, `latent_blocks`,
  `dec_blocks`, `heads`, `ffn_expansion`). They define the 10,132,701-parameter
  architecture verified against upstream Histoformer/NAFNet by
  `tests/test_v17_reference_equivalence.py`. Changing them invalidates that and
  makes checkpoints incompatible.
- **Do not set `ffn_full_width: true` or `norm: instance`** on this run. Both are
  unmeasured sweep options; `ffn_full_width` also adds 3.3 M params and will OOM
  a laptop.
- **Do not lower `patch` to fix OOM.** See §4.
- **Do not suggest deleting `runs/`** to fix anything.
- **Do not skip `python tests/run_all.py`.** It is 20 minutes against days of
  wasted laptop time.
- **Do not invent numbers.** If they haven't reported a PSNR, you don't know it.

---

## 9. Reference — non-obvious facts about this codebase

Useful if you are asked to reason about it. Each is verified, not assumed.

- **Params: 10,132,701.** If `count_params` prints anything else, the config was
  edited.
- **Encoder/decoder blocks are numerically identical to published Histoformer and
  NAFNet** — verified by weight-copy and tensor diff (`max|Δ| ≤ 1.8e-07`).
- **Input is reflect-padded to a multiple of 32**, not 8. At 8, `HW % num_heads`
  fails at the latent for 2, 4 and 8 heads.
- **The DHSA sort is `stable=True` and runs in fp32 even under AMP.** bf16
  collapses a 147 k-element map to ~1.3 k distinct values (99.1 % tied),
  destroying the intensity ordering the mechanism depends on.
- **EMA updates once per optimizer step**, not per micro-batch. Validation and
  both gates read the EMA copy, not the live weights.
- **The val split is by scene, never by frame.** Frames within a scene are
  near-duplicates; a frame split leaks and every gate reads high.
- **Effective batch = `micro_batch × accum`.** Keep ≥ 8.
- **Stage 3 (scene TTA) trains at inference time.** Legitimate for benchmark
  scoring, inadmissible for deployment. Always report Stage 2 and Stage 3 as
  separate rows.
- **FLOPs have never been measured.** An old "~13–14 GFLOPs" estimate was
  withdrawn. Do not quote a FLOP number.

Deeper background, in decreasing order of usefulness to you:
`TRAINING_GUIDE.md` (what the human sees) · `README.md` ·
`ARCHITECTURE_SPEC.md` §0.0 (plain-English glossary of every acronym) ·
`PROGRESS_LOG.md` (what was built, what broke, measured numbers).

---

## 10. First-reply checklist

Ask for these before giving advice:

1. Output of the GPU check in §2 — name and VRAM.
2. Whether `python tests/run_all.py` printed `14/14 suites passed`.
3. The dataset counts from §6.
4. Which stage they are on, and the last 20 log lines.

Then set expectations per §7 **before** they commit days of laptop time.
