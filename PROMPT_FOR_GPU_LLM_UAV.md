# TASK: Run DGRNet Phase 1 (UAV-Rain1k pre-training) on this GPU machine

You are operating a machine-learning training run on a GPU box. Follow this
document exactly. It is complete — you do not need to read the codebase to do
this job, though you may read files to diagnose an error.

---

## HARD RULES — read before your first command

1. **Do NOT edit any `.py` file.** Everything you need to change lives in one
   YAML config. If you believe a code change is required, STOP and report to the
   user instead of editing.
2. **Do NOT change anything under `model:` in the config** (`width`,
   `enc_blocks`, `latent_blocks`, `dec_blocks`, `heads`, `ffn_expansion`,
   `ffn_full_width`, `grounding_width`, `sft_placement`, `norm`,
   `crude_skip`). Those define a 10,132,701-parameter architecture verified
   against the published Histoformer and NAFNet sources. Changing them
   invalidates that and makes the checkpoint incompatible with Phase 2.

   **The ONE exception is `model: use_checkpoint:`** — it is a memory/speed
   trade-off, not an architecture change, and Step 3c may tell you to change
   it. It is the only key under `model:` you may touch.
3. **Run ONE command at a time. Wait for it to finish. Read its output before
   running the next one.**
4. **Never delete the `runs/` directory.** It holds every checkpoint and resume
   point. Deleting it destroys the run.
5. **Training is resumable.** After ANY interruption — Ctrl+C, crash, power
   loss, OOM — re-run the exact same command. It continues from the last
   checkpoint. Never start over.
6. **Do not invent numbers.** If a metric has not been printed, you do not know
   it. Quote only what the terminal actually showed.
7. If a step's "STOP IF" condition is met, **stop and report**. Do not work
   around it.

---

## CONTEXT

DGRNet removes rain and raindrops from images. The plan has two phases:

- **Phase 1 (THIS TASK): pre-train on UAV-Rain1k** — 800 paired aerial images of
  rain streaks. Trained from scratch.
- **Phase 2 (LATER, not now): fine-tune on Raindrop Clarity** — the real target
  dataset, initialised from the Phase 1 weights.

Terminology note: the user may call this "fine-tuning", but **Phase 1 trains from
scratch.** There is no starting checkpoint to load. Do not look for one, and do
not set `init_from` — that key is for Phase 2 only.

### Expected directory layout

```
RainDrop/
├── DATASET/
│   └── UAV-Rain1k/UAV-Rain1k/
│       ├── train/input/   1.png … 800.png   (rainy)
│       ├── train/target/  1.png … 800.png   (clean)
│       ├── test/input/    1.png … 220.png
│       └── test/target/   1.png … 220.png
└── DGRNET/          ← the repo. cd here. Run EVERY command from here.
```

The doubled `UAV-Rain1k/UAV-Rain1k` is intentional — that is how the archive
extracts. If the actual layout differs, change `data_root` in the config to
match. **Change the config, never the code.**

### The config you will use

`dgrnet/configs/dgrnet_uav_rain1k.yaml` — every tunable is marked `# <-- TUNE`.

---

## STEP 1 — Environment check

```bash
cd <path to>/DGRNET
python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); print('vram_gb', round(torch.cuda.get_device_properties(0).total_memory/1e9,1) if torch.cuda.is_available() else 0)"
```

**STOP IF** `cuda` is `False` — report it. Training on CPU would take weeks.

Record the GPU name and VRAM; you need them in Step 3.

```bash
python -m dgrnet.tools.count_params
```

**STOP IF** the total is not `10,132,701` — the config has been altered.

### Confirm the dataset is where the config expects

```bash
python -c "import os; r='../DATASET/UAV-Rain1k/UAV-Rain1k'; [print(f'{s}/{k}:', len(os.listdir(os.path.join(r,s,k))) if os.path.isdir(os.path.join(r,s,k)) else 'MISSING') for s in ('train','test') for k in ('input','target')]"
```

Expect roughly `train/input: 800`, `train/target: 800`, `test/input: 220`,
`test/target: 220`. Small variations are fine.

**STOP IF** anything says `MISSING` or `0`. Find the real path on disk, then edit
ONLY the `data_root:` line in `dgrnet/configs/dgrnet_uav_rain1k.yaml`.
`data_root` is relative to the repo root, or may be an absolute path.

---

## STEP 2 — Verify the install

```bash
python tests/run_all.py
```

Takes 10–30 minutes. The last line must read `N/N suites passed`.

Some suites print `SKIPPED` — that is normal and NOT a failure. They skip when
optional assets (the `Histoformer/` / `NAFNet/` reference clones, or a
`Dataset/` folder) are absent.

**STOP IF** any suite reports `FAIL`. Copy the failing section and report it. Do
not begin training on a failing install.

---

## STEP 3 — Set precision and batch size for this GPU

Open `dgrnet/configs/dgrnet_uav_rain1k.yaml`. Change exactly these.

### 3a. `amp_dtype`

| GPU | Set |
|---|---|
| RTX 30xx / 40xx / 50xx, A100, H100, L4, A6000 | `bf16` |
| RTX 20xx, GTX 16xx, T4, V100 | `fp16` |
| Unsure | `fp16` (works everywhere, marginally slower on new cards) |

### 3b. `stage1_curriculum` — from your VRAM

The shipped values are sized for a laptop. On a real GPU, raise them.

**8 GB or less** — leave the file as shipped.

**12–16 GB:**
```yaml
stage1_curriculum:
  - {until_step: 8000,  patch: 128, micro_batch: 8, accum: 2}
  - {until_step: 14000, patch: 160, micro_batch: 4, accum: 2}
  - {until_step: 18000, patch: 192, micro_batch: 2, accum: 4}
```

**24 GB or more:**
```yaml
stage1_curriculum:
  - {until_step: 8000,  patch: 128, micro_batch: 16, accum: 1}
  - {until_step: 14000, patch: 160, micro_batch: 8,  accum: 2}
  - {until_step: 18000, patch: 192, micro_batch: 4,  accum: 4}
```

Also set the Stage-0 `micro_batch:` (the one near `steps:`) to `16` if you have
12 GB or more.

### 3c. Optional speed-up

With 16 GB or more, set `use_checkpoint: false` — roughly 30 % faster. If it then
runs out of memory, set it back to `true`.

**Keep YAML indentation exactly as shown. Spaces only, never tabs.**

### 3d. Optional VRAM measurement

```bash
python -m dgrnet.tools.profile_mem --device cuda
```

Informational only, and **it does NOT read your config.** It profiles a built-in
128/192/256/384 curriculum at its own batch sizes, always in bf16 — different
values from the ones you just set in 3b. Use it for a rough sense of headroom on
this card, **not** to validate your edits. It does not gate anything.

---

## STEP 4 — Derive the mask floor (DO NOT SKIP)

```bash
python -m dgrnet.tools.measure_mask_floor --config dgrnet/configs/dgrnet_uav_rain1k.yaml
```

Takes a few minutes.

**Decide from the FINAL verdict line only — the very last non-blank line of the
output.** The tool may also print a line like `RECOMMENDED MASK_FLOOR = 1.033`
higher up; that is informational. **Ignore it unless the final line tells you to
change something.** Acting on the `RECOMMENDED` line alone is the single easiest
way to get this step wrong.

| The FINAL line says | Action |
|---|---|
| `current floor sits INSIDE the empty gap: correct, no change needed.` | Change nothing. Continue to Step 5. |
| `and cannot amplify anything. No change needed.` (a `BENIGN` block) | Change nothing. Continue to Step 5. |
| `!! CURRENT FLOOR IS TOO LOW ...` | In the config, uncomment `mask_floor:` and set it to the `RECOMMENDED MASK_FLOOR` value printed above. Continue. |
| `!! CURRENT FLOOR IS TOO HIGH ...` | Same: uncomment `mask_floor:` and set it to the `RECOMMENDED MASK_FLOOR` value. Continue. |
| a `NOT BENIGN` block | **STOP AND REPORT.** Do not train. |
| anything else, or you are unsure which row applies | **STOP AND REPORT**, pasting the last 15 lines. Do not guess. |

To set the value, find this commented line in the config and uncomment it,
replacing the number with the one the tool printed:

```yaml
# mask_floor: 0.25        # <-- TUNE  UNCOMMENT and set to the value printed by
```
becomes:
```yaml
mask_floor: 1.033
```

**It must be a TOP-LEVEL key — start it at column 0, with no indentation.** If
you indent it under `model:` or `loss:` it is silently ignored and the default
0.25 is used instead, which is exactly the silent failure this step exists to
prevent. If you cannot find the commented line, add `mask_floor: <value>` as a
new line at column 0 anywhere in the file.

Verify it took effect before continuing:

```bash
python -c "import yaml; c=yaml.safe_load(open('dgrnet/configs/dgrnet_uav_rain1k.yaml')); print('mask_floor =', c.get('mask_floor', 'NOT SET (default 0.25 will be used)'))"
```

**Why this matters:** the shipped `MASK_FLOOR = 0.25` was measured on a different
dataset where every crop contains raindrops, so the floor never activates. UAV
aerial images contain genuinely rain-free regions, so here it does activate — and
a wrong value trains the mask branch to hallucinate rain out of sensor noise.
That failure produces a completely healthy-looking loss curve, so it will not
show up any other way.

---

## STEP 5 — Stage 0 (grounding warm-up, ~30–60 min)

```bash
python -m dgrnet.train.stage1_pretrain --stage 0 --config dgrnet/configs/dgrnet_uav_rain1k.yaml
```

The first run spends 10–30 minutes reading every image (`computing mask scales`).
This happens once; later runs reuse the cache.

At the end it prints a Gate 0 box:

```
==================================================================
[stage0] GATE 0 -- mask IoU (EMA weights, threshold 0.5)
  aggregate IoU : 0.4132   (gate: >= 0.55)
  per-image mean: 0.3980   worst frame: 0.1102
  frames        : 80  (0 with no drops in either)
  RESULT        : FAIL
==================================================================
```

### IMPORTANT — a Gate 0 FAIL here is EXPECTED and does NOT block you

The 0.55 bar was calibrated for lens raindrops, which are compact blobs. UAV rain
streaks are thin and elongated, and IoU is harsh on thin structures — a one-pixel
offset on a two-pixel-wide streak can halve the score while the mask is
qualitatively fine. The config ships `gate0_strict: false` precisely so this does
not stop the run.

Whatever the result, run the diagnostic sweep:

```bash
python -m dgrnet.tools.eval_gate0 --config dgrnet/configs/dgrnet_uav_rain1k.yaml --sweep
```

Then decide:

| Situation | Action |
|---|---|
| `RESULT: PASS` | Go to Step 6. |
| FAIL, but the sweep shows a **higher IoU at some other threshold** | The mask branch DID learn the streaks; it is mis-calibrated, not untrained. Record the sweep table and go to Step 6. |
| FAIL, and IoU is **below ~0.15 at every threshold** | The mask branch learned nothing. Raise `steps:` from `2000` to `5000` and re-run Step 5 once. If still below 0.15, **STOP AND REPORT**. |

**Do NOT lower `gate0_mask_threshold` to make the gate pass.** The value 0.5 is
what the network's conditioning path assumes internally.

Confirm the checkpoint exists before continuing:

```bash
python -c "import os; print('stage0.pth:', os.path.exists('runs/uav_rain1k/stage0.pth'))"
```

If it printed `False`, look for `runs/uav_rain1k/stage0_FAILED_GATE.pth` — that
means strict mode was on. Set `gate0_strict: false` in the config and re-run
Step 5.

---

## STEP 6 — Stage 1 (main training, several hours to ~2 days)

```bash
python -m dgrnet.train.stage1_pretrain --stage 1 --config dgrnet/configs/dgrnet_uav_rain1k.yaml 2>&1 | tee training_log.txt
```

`tee` writes everything to `training_log.txt` while still showing it. Use it —
that file is what you report at the end.

If the shell has no `tee`:

```bash
python -m dgrnet.train.stage1_pretrain --stage 1 --config dgrnet/configs/dgrnet_uav_rain1k.yaml > training_log.txt 2>&1
```

(the terminal will then look idle — that is correct, output is going to the file)

### Reading the output

Progress lines, every 25 steps. Note `total=` comes **last**, after the
individual loss terms:

```
[stage1] 500/18000 lr=2.94e-04  char=0.3355  log=0.1189  ssim=1.0000  fft=0.1353  aux=0.3319  mask=1.4990  total=0.6093
```

Validation lines, every 500 steps — **these are the ones that matter**. `(n=30)`
is the number of frames scored, set by `val_max_batches`:

```
[stage1] VAL step 500  psnr=24.3312  ssim=0.7811  lpips=0.2904  score=31.6871  (n=30)
[stage1] new best score 31.6871 -> stage1_best.pth
```

The exact numbers above are illustrative — do not expect these values.

### How to judge progress

- **`psnr` should trend UP** over thousands of steps. It will not rise every
  single time; down-then-up is normal.
- **`total` (training loss) is NOISY and will NOT fall smoothly.** Do not
  diagnose from consecutive lines. Compare step 500 against step 5000, never step
  500 against step 525.
- **`ssim` term rising early is EXPECTED** — the perceptual losses phase in
  between `ramp_start` and `ramp_end`. It is not a regression.
- **`mask` moving slowly is EXPECTED** — that branch runs at 1/10th the learning
  rate.

### Watch for overfitting — this dataset is small

800 training images is small; the run makes many passes over the same data. If
**training loss keeps falling while validation `psnr` plateaus or declines for 5+
consecutive validations**, the model is overfitting. Stop with Ctrl+C and report
it — `stage1_best.pth` already holds the best weights, so nothing is lost.

### STOP AND REPORT immediately if

- any line contains `nan` or `inf`
- `psnr` is still below 18 after 5,000 steps
- the process exits with a traceback not covered in Troubleshooting

---

## STEP 7 — Score the held-out test split

When Stage 1 finishes it prints:

```
[stage1] BEST score 32.4411 at step 17000 (psnr=25.9902 ssim=0.8104 lpips=0.2511) -> stage1_best.pth
```

Then run both of these:

```bash
python -m dgrnet.tools.evaluate --config dgrnet/configs/dgrnet_uav_rain1k.yaml --weights runs/uav_rain1k/stage1_best.pth --split test
```

```bash
python -m dgrnet.tools.evaluate --config dgrnet/configs/dgrnet_uav_rain1k.yaml --weights runs/uav_rain1k/stage1_best.pth --split test --tta
```

The second runs 8-fold geometric TTA at each of 3 scales — **24 forward passes
per frame, roughly 25× slower** — and gives the higher number. On 220 test
images this can take a while; that is expected.

**Report these as two separate rows. Never merge them or quote only the TTA
number.** During training, validation used a slice held out of `train/`, and
`stage1_best.pth` was *chosen* by maximising it — so that number is optimistic.
The `test/` split was never used for training or selection, which is why it is
the honest one.

### Optional — look at the output

```bash
python -m dgrnet.infer.predict_cli --weights runs/uav_rain1k/stage1_best.pth --input ../DATASET/UAV-Rain1k/UAV-Rain1k/test/input --output restored_test --save-mask --limit 10
```

Writes cleaned images to `restored_test/`. The `_mask.png` files show where the
model thinks the rain is (white = rain) — the fastest visual sanity check.

---

## TROUBLESHOOTING

### `CUDA out of memory`

The most common failure. In `stage1_curriculum`, for every line **whose
`micro_batch` is greater than 1**: halve `micro_batch` and double `accum`. A line
already at `micro_batch: 1` cannot be halved — leave it alone. If a
`micro_batch: 1` line still runs out of memory with `use_checkpoint: true`
already set, **STOP AND REPORT**.

```yaml
  - {until_step: 8000, patch: 128, micro_batch: 8, accum: 2}   # before
  - {until_step: 8000, patch: 128, micro_batch: 4, accum: 4}   # after
```

Also set `use_checkpoint: true`. Then re-run the same command — it resumes;
nothing is lost.

**Halving one while doubling the other keeps training mathematically identical.
NEVER reduce `patch` to fix OOM** — that changes what the model learns.

### `ModuleNotFoundError: No module named 'dgrnet'`

You are in the wrong directory. `cd` to the repo root — the folder that directly
contains a `dgrnet/` folder and a `tests/` folder. The repo root's own name does
not matter.

If you are already there and it still fails, check the **inner package folder's**
capitalisation:

```bash
python -c "import os; print([e.name for e in os.scandir('.') if e.is_dir() and e.name.lower()=='dgrnet'])"
```

It must print `['dgrnet']` in lowercase. If it prints `['DGRNET']`, Python will
refuse to import it. Rename it — on Windows this needs two steps because the
filesystem ignores case:

```bash
mv DGRNET __tmp__ && mv __tmp__ dgrnet
```

(This has actually happened in this project, which is why the check is here.)

### `RuntimeError: The dataset is EMPTY`

`data_root` is wrong. Re-run the dataset check in Step 1 and fix `data_root:`.

### `RuntimeError: Gate 0 FAILED`

`gate0_strict` is `true`. For UAV-Rain1k set it to `false` and re-run Step 5.

### `nan` or `inf` in the loss

Set `amp_dtype: fp16` (if it was `bf16`), or `amp: false` to disable mixed
precision entirely. Re-run — it resumes.

### The run was interrupted / machine rebooted

Re-run the exact same command. It prints `RESUMED from ... at step N`. You lose
at most `ckpt_every` (250) steps.

### It is much slower than expected

Confirm `cuda` is `True` (Step 1) and that nothing else is using the GPU
(`nvidia-smi`).

---

## NEVER DO THESE

- Edit any `.py` file
- Change anything under `model:` in the config
- Set `ffn_full_width: true` (adds 3.3 M parameters, will run out of memory)
- Set `norm: instance` (untested option)
- Reduce `patch` to fix an out-of-memory error
- Delete `runs/`
- Lower `gate0_mask_threshold` to make Gate 0 pass
- Report a number that was not printed by a command
- Proceed past a `STOP IF` condition

---

## REPORT BACK

When finished, or when stopped by any `STOP IF`, provide:

1. GPU name and VRAM
2. Result of `python tests/run_all.py` (the final `N/N suites passed` line)
3. The mask-floor outcome from Step 4 (which of the three, and the value used)
4. The full Gate 0 box from Step 5, plus the `--sweep` table
5. The final `BEST score ...` line from Stage 1
6. **Both** test-set rows from Step 7 (non-TTA and TTA)
7. Every config value you changed, and why
8. `training_log.txt`

### Interpreting the final number honestly

There is no published pass/fail bar for UAV-Rain1k in this project. The
`>= 26.5 dB` gate mentioned elsewhere in the repository is for the **Raindrop
Clarity** dataset in Phase 2 — **do not apply it here**, and do not describe this
run as passing or failing that gate.

Also be aware: UAV-Rain1k is a paired dataset, which means one of DGRNet's
distinguishing components (the auxiliary head that predicts an intermediate
degradation state) cannot be exercised on it. A good result here therefore does
**not** validate that part of the design. Say so if you write a summary.

The purpose of Phase 1 is a solid set of starting weights for Phase 2, not a
headline number.
