# DGRNet — GPU Runbook (UAV-Rain1k → Raindrop Clarity)

Two-phase plan: **pre-train on UAV-Rain1k, then fine-tune on Raindrop Clarity.**

Every command runs from the repo root (`RainDrop/DGRNET/`).

```
RainDrop/
├── DATASET/
│   ├── DayRainDrop_Train/DayRainDrop_Train/{Blur,Clear,Drop}/<scene>/*.png
│   ├── NightRainDrop_Train/NightRainDrop_Train/{Blur,Clear,Drop}/<scene>/*.png
│   └── UAV-Rain1k/UAV-Rain1k/{train,test}/{input,target}/*.png
└── DGRNET/        <- repo root, cd here
```

The doubled folder names are how the archives extract; the configs already
match. If your layout differs, change `data_root` / `roots` in the config —
never the code.

---

## 0. Once, before anything

```bash
python tests/run_all.py                                   # must be all-green
python -c "import torch;print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory/1e9)"
python -m dgrnet.tools.count_params                       # must print 10,132,701
python -m dgrnet.tools.profile_mem --device cuda          # peak VRAM per phase
```

**`profile_mem` first.** VRAM has never been measured; every `micro_batch` in
the configs is an estimate. If a phase OOMs: halve `micro_batch`, double
`accum`. Never lower `patch` to fix OOM — that changes what the model learns.

Set `amp_dtype` in both configs: `bf16` on RTX 30/40/50-series or A100,
`fp16` on RTX 20-series / GTX 16-series.

---

## Phase 1 — UAV-Rain1k

### 1a. Derive the mask floor (do not skip)

```bash
python -m dgrnet.tools.measure_mask_floor --config dgrnet/configs/dgrnet_uav_rain1k.yaml
```

`MASK_FLOOR = 0.25` was measured on Raindrop Clarity, where **every** crop
contains drops so the floor never engages. UAV-Rain1k is aerial imagery with
genuinely rain-free regions, so here the floor **does** engage — and a wrong
value trains Φ_M to hallucinate rain from sensor noise, with no signature in
the loss curve.

* `RECOMMENDED MASK_FLOOR = x.xxx` → uncomment `mask_floor:` in the config and
  set it.
* `BENIGN` → leave it; the floor is inert on this data.
* `NOT BENIGN` → stop. The mask target is not separable; investigate before
  burning GPU time.

### 1b. Stage 0 — grounding warm-up + Gate 0

```bash
python -m dgrnet.train.stage1_pretrain --stage 0 --config dgrnet/configs/dgrnet_uav_rain1k.yaml
```

Gate 0 (mask IoU ≥ 0.55) runs automatically at the end.

**Expect it to be marginal on UAV-Rain1k.** The 0.55 bar was set for lens
raindrops — compact blobs. Rain streaks are thin and elongated, and IoU is
harsh on thin structures: a one-pixel offset on a two-pixel streak can halve it
while the mask is qualitatively fine. The config ships `gate0_strict: false`
for exactly this reason, so a low score will not block you.

Before concluding anything, sweep the binarisation threshold:

```bash
python -m dgrnet.tools.eval_gate0 --config dgrnet/configs/dgrnet_uav_rain1k.yaml --sweep
```

If it clears the bar at a different threshold, Φ_M **did** learn the streaks
and is merely mis-calibrated — a much easier problem. Do not simply lower the
gate: 0.5 binarisation is what the SFT conditioning path assumes.

### 1c. Stage 1 — main pre-training

```bash
python -m dgrnet.train.stage1_pretrain --stage 1 --config dgrnet/configs/dgrnet_uav_rain1k.yaml
```

Resumable: re-run the identical command after any interruption.

**800 training images is small** — roughly 160 epochs at the shipped
curriculum. Watch for train/val divergence: falling training loss with a flat
or falling val PSNR means overfitting. Stop and use `stage1_best.pth`.

### 1d. Score the untouched test split

```bash
python -m dgrnet.tools.evaluate --config dgrnet/configs/dgrnet_uav_rain1k.yaml \
    --weights runs/uav_rain1k/stage1_best.pth --split test
```

Validation during training uses a 10% hash holdout of `train/`; `stage1_best.pth`
was *selected* on it, so it is not an unbiased estimate. `test/` is untouched by
training and selection — that is the honest number. Add `--tta` for the
benchmark-quality figure and **report the two as separate rows.**

---

## Phase 2 — Raindrop Clarity (fine-tune)

`dgrnet_clarity_gpu.yaml` already sets
`init_from: runs/uav_rain1k/stage1_best.pth`.

`init_from` loads **weights only** — optimizer, EMA count, step and LR schedule
all restart. A fine-tune is a new run with its own schedule; carrying Adam
moments across a different data distribution would be wrong. To train Clarity
from scratch instead, comment that line out.

```bash
# 2a. mask floor on Clarity (Day is UNVALIDATED; only night was measured)
python -m dgrnet.tools.measure_mask_floor --config dgrnet/configs/dgrnet_clarity_gpu.yaml

# 2b. Stage 0 -- Gate 0 is STRICT here; 0.55 is the bar this dataset was set for
python -m dgrnet.train.stage1_pretrain --stage 0 --config dgrnet/configs/dgrnet_clarity_gpu.yaml

# 2c. Stage 1 -- Gate 1 (>= 26.5 dB) is the decision point for the rest of the budget
python -m dgrnet.train.stage1_pretrain --stage 1 --config dgrnet/configs/dgrnet_clarity_gpu.yaml

# 2d. Stage 2 -- ONLY after Gate 1 clears. Set use_lpips: true first.
python -m dgrnet.train.stage1_pretrain --stage 2 --config dgrnet/configs/dgrnet_clarity_gpu.yaml
```

### What changes between the two phases, and why

| | UAV-Rain1k | Raindrop Clarity |
|---|---|---|
| Data | paired (`input`, `target`) | triplets (`Drop`, `Blur`, `Clear`) |
| `x0` | **== `b0`** | the real intermediate (`Blur`) |
| `w_aux` | **0.05** | **0.30** |
| Gate 0 | `strict: false` | `strict: true` |
| Split | 10% hash holdout of `train/` | scene-level holdout |
| Stage 3 | inapplicable (no scenes) | applicable |

**The `w_aux` difference is the important one.** DGRNet's distinguishing idea is
the auxiliary head predicting the intermediate state `x0` — "drops removed,
background still defocused" — which forces the network to represent the operator
decomposition internally. UAV-Rain1k has no such intermediate: `x0 == b0`, so the
aux head degenerates to ordinary deep supervision. It is still useful, but at
0.30 it would over-weight a duplicate of the main loss, hence 0.05 there and the
full 0.30 on Clarity.

**So a good UAV-Rain1k result does not validate the aux-head design** — that
mechanism is only exercised in Phase 2.

---

## Use a trained model

```bash
python -m dgrnet.infer.predict_cli --weights runs/clarity_gpu/stage1_best.pth \
    --input <folder of images> --output restored --save-mask [--tta]
```

Padding is internal; output size equals input size. `--save-mask` writes the
predicted drop map — the fastest visual check that training worked.

---

## Files

| | |
|---|---|
| UAV config | `dgrnet/configs/dgrnet_uav_rain1k.yaml` |
| Clarity config | `dgrnet/configs/dgrnet_clarity_gpu.yaml` |
| Outputs | `runs/uav_rain1k/`, `runs/clarity_gpu/` |
| Best model | `runs/<x>/stage1_best.pth` |
| Resume point | `runs/<x>/stage1_latest.pth` |

Never delete `runs/` — it holds every resume point and best checkpoint.
