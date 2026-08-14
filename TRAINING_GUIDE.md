# DGRNet — Training Guide

**For the person actually running the training. No prior knowledge assumed.**

You are going to train an AI model that removes raindrops from photos. You do not
need to understand how it works. You need to follow the steps in order and read
the "Did it work?" box after each one.

**Time needed:** about 1 hour of your attention, spread over 2–5 days of the
laptop running on its own.

> **The single most important thing:** the training saves its progress every few
> minutes. If your laptop shuts down, crashes, or you close the window — **just
> run the same command again.** It picks up where it stopped. You will not lose
> your work. Do not start over.

---

## Table of contents

1. [What you need before starting](#1-what-you-need-before-starting)
2. [Install Python](#2-install-python)
3. [Get the code](#3-get-the-code)
4. [Install the code's requirements](#4-install-the-codes-requirements)
5. [Download the dataset](#5-download-the-dataset)
6. [Put the dataset in the right place](#6-put-the-dataset-in-the-right-place)
7. [Check everything works](#7-check-everything-works-do-not-skip)
8. [Find out if you have a usable graphics card](#8-find-out-if-you-have-a-usable-graphics-card)
9. [Adjust two settings for your laptop](#9-adjust-two-settings-for-your-laptop)
10. [Step A — the warm-up run (~1 hour)](#10-step-a--the-warm-up-run-1-hour)
11. [Step B — the main run (1–4 days)](#11-step-b--the-main-run-14-days)
12. [Reading the output](#12-reading-the-output)
13. [Stopping and restarting](#13-stopping-and-restarting)
14. [When it's finished](#14-when-its-finished)
15. [Things that go wrong](#15-things-that-go-wrong)
16. [What to send back](#16-what-to-send-back)

---

## 1. What you need before starting

| | |
|---|---|
| A laptop | Windows, Mac or Linux |
| Free disk space | **40 GB** |
| Internet | to download ~10 GB once |
| Time | the laptop must run for 1–4 days, mostly unattended |
| A graphics card (GPU) | **Strongly recommended.** Without one this takes weeks instead of days — see [step 8](#8-find-out-if-you-have-a-usable-graphics-card). |

**Settings to change on your laptop before you start:**

- **Stop it sleeping.** Windows: Settings → System → Power → Screen and sleep →
  set *"When plugged in, put my device to sleep after"* to **Never**.
  Mac: System Settings → Displays → Advanced → *"Prevent automatic sleeping when
  the display is off"* → **on**.
- **Keep it plugged in.** The whole time.
- **Give it air.** It will get hot and run its fans for days. Don't leave it on a
  bed, blanket or sofa cushion — put it on a hard, flat surface.

---

## 2. Install Python

Python is the programming language the code is written in.

1. Go to **https://www.python.org/downloads/release/python-3127/**
2. Scroll to the bottom, download the installer for your system
   (Windows users: *"Windows installer (64-bit)"*).
3. Run it. **On the first screen, tick the box that says "Add python.exe to
   PATH".** This is easy to miss and everything fails later without it.
4. Click *Install Now*.

**Did it work?** Open a terminal:
- **Windows:** press `Win`, type `powershell`, press Enter.
- **Mac:** press `Cmd+Space`, type `terminal`, press Enter.
- **Linux:** `Ctrl+Alt+T`.

Type this and press Enter:

```
python --version
```

You should see `Python 3.12.7`. If you see *"not recognised"* or a different
version, the PATH box wasn't ticked — reinstall and tick it.

> Keep this terminal window open. Every command in this guide goes in it.

---

## 3. Get the code

If you were given a ZIP file, unzip it somewhere easy to find and skip to the
"Did it work?" box below.

Otherwise, download it from GitHub with these commands (replace the URL with the
one you were given):

```
cd Desktop
git clone https://github.com/<the-url-you-were-given>.git DGRNet
cd DGRNet
```

If `git` is not installed, go to the GitHub page in a browser, click the green
**Code** button → **Download ZIP**, then unzip it to your Desktop and rename the
folder to `DGRNet`.

**Every command from here on must be run from inside the `DGRNet` folder.** To get
there:

```
cd Desktop/DGRNet
```

**Did it work?** Type `dir` (Windows) or `ls` (Mac/Linux). You should see names
including `dgrnet`, `tests`, `README.md`, `requirements.txt`.

---

## 4. Install the code's requirements

These are the extra pieces of software the code depends on.

**If you have an NVIDIA graphics card**, run this first — it installs the version
that can use your card:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**If you don't, or you're not sure**, skip that and just run the next command.
You can redo it later.

Then, for everyone:

```
pip install -r requirements.txt
```

This takes 5–15 minutes and prints a lot of text. That's normal.

**Did it work?** Run:

```
python -c "import torch; print('torch', torch.__version__)"
```

You should see a version number like `torch 2.9.1`. Any error here means the
install failed — see [section 15](#15-things-that-go-wrong).

---

## 5. Download the dataset

The dataset is ~12,000 photographs the model learns from.

**Download link:**
https://drive.google.com/file/d/1TW8xanl0FzkTjyoxtxeM22nkioppGJ6S/view?usp=sharing

1. Open the link in a browser.
2. Click the **download** icon (arrow) at the top right.
3. Google will warn *"Google Drive can't scan this file for viruses"* because it
   is large. Click **Download anyway**.
4. It is several GB. Leave it running.

> If Google says *"Download quota exceeded"*, too many people have downloaded it
> today. Wait 24 hours, or right-click → *Make a copy* into your own Drive and
> download from there.

---

## 6. Put the dataset in the right place

1. Unzip the file you downloaded. (Windows: right-click → *Extract All*.)
2. Inside, find the folder that directly contains three folders named
   **`Drop`**, **`Blur`** and **`Clear`**. It may be nested a level or two deep —
   keep opening folders until you see those three names together.
3. In your `DGRNet` folder, create a folder called `Dataset`.
4. Move that folder into `Dataset` and **rename it exactly**
   `Day_RainDrop_Train`.

When you're done, it must look **exactly** like this:

```
DGRNet/
└── Dataset/
    └── Day_RainDrop_Train/
        ├── Blur/
        ├── Clear/
        └── Drop/
```

> **All three folders are required.** `Blur` in particular is not optional and
> must not be replaced with a copy of `Clear` — the model uses the difference
> between `Drop` and `Blur` to learn where the raindrops are. Substituting
> `Clear` doesn't crash; it just quietly trains a much worse model.

**Did it work?** Run:

```
python -c "import os; d='Dataset/Day_RainDrop_Train'; [print(f'{s}:', len(sum([f for _,_,f in os.walk(os.path.join(d,s))],[]))) for s in ('Drop','Blur','Clear')]"
```

You should see three lines with roughly equal, large numbers, e.g.:

```
Drop: 4713
Blur: 4713
Clear: 4713
```

If you see `0`, or the numbers are very different from each other, the folders
are in the wrong place or nested one level too deep. Go back to step 2.

---

## 7. Check everything works (do not skip)

This runs the code's own self-tests. It takes 10–25 minutes and proves the
software is correctly installed **before** you commit days of laptop time.

```
python tests/run_all.py
```

**Did it work?** The last line must say:

```
  14/14 suites passed
```

If any suite says `FAIL`, **stop and report it** — do not start training. Copy
the whole output and send it back. See [section 16](#16-what-to-send-back).

---

## 8. Find out if you have a usable graphics card

```
python -c "import torch; print('GPU available:', torch.cuda.is_available()); print('GPU name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); print('GPU memory GB:', round(torch.cuda.get_device_properties(0).total_memory/1e9,1) if torch.cuda.is_available() else 0)"
```

**If it says `GPU available: True`** — good. Write down the memory number, you
need it in the next step.

**If it says `GPU available: False`:**
- You may have an NVIDIA card but the wrong software. Go back to
  [step 4](#4-install-the-codes-requirements) and run the `cu121` command.
- If you have no NVIDIA card (Mac, or a laptop with only Intel/AMD graphics),
  training will use the main processor instead. **This is roughly 30–50× slower —
  weeks, not days.** Stop here and check with whoever gave you this task before
  continuing. Everything below still works, it just takes far too long.

---

## 9. Adjust two settings for your laptop

Open `dgrnet/configs/dgrnet_laptop_day.yaml` in a text editor (Notepad is fine).
Change exactly two things.

### Setting 1 — `amp_dtype`

Find the line `amp_dtype: fp16`. Look at your GPU name from step 8:

| Your GPU | Set it to |
|---|---|
| RTX 3050, 3060, 4050, 4060, 4070, 5060 … (RTX **30/40/50** series) | `bf16` |
| RTX 2060, 2070, GTX 1650, GTX 1660 … (RTX **20** / GTX series) | `fp16` |
| Not sure | `fp16` — it works everywhere, just slightly slower on new cards |

### Setting 2 — batch size, from your GPU memory

Find the block that starts `stage1_curriculum:`. Replace those three lines using
the table below.

**6 GB or less:**
```yaml
stage1_curriculum:
  - {until_step: 12000, patch: 128, micro_batch: 2, accum: 8}
  - {until_step: 20000, patch: 160, micro_batch: 1, accum: 8}
  - {until_step: 25000, patch: 192, micro_batch: 1, accum: 8}
```

**8 GB (leave the file as it is — this is the default):**
```yaml
stage1_curriculum:
  - {until_step: 12000, patch: 128, micro_batch: 4, accum: 4}
  - {until_step: 20000, patch: 160, micro_batch: 2, accum: 4}
  - {until_step: 25000, patch: 192, micro_batch: 1, accum: 8}
```

**12 GB or more:**
```yaml
stage1_curriculum:
  - {until_step: 12000, patch: 128, micro_batch: 8, accum: 2}
  - {until_step: 20000, patch: 160, micro_batch: 4, accum: 2}
  - {until_step: 25000, patch: 192, micro_batch: 2, accum: 4}
```

> Save the file. **Keep the spacing exactly as shown** — this file format cares
> about indentation. Use spaces, never tabs.

---

## 10. Step A — the warm-up run (~1 hour)

This trains a small part of the model first. It must finish before step B.

**First, one quick check (2 minutes).** This confirms the raindrop labels in your
copy of the dataset are usable:

```
python -m dgrnet.tools.measure_mask_floor --config dgrnet/configs/dgrnet_laptop_day.yaml
```

Read the last few lines. **`BENIGN` or `RECOMMENDED MASK_FLOOR` = fine, carry on.**
If it says **`NOT BENIGN`**, stop and report it — it usually means the `Blur`
folder isn't the right images, and training would waste days.

Now the warm-up itself:

```
python -m dgrnet.train.stage1_pretrain --stage 0 --config dgrnet/configs/dgrnet_laptop_day.yaml
```

The first time you run this it will spend 10–30 minutes reading every image
before training starts (it prints `computing mask scales for ...`). That is
normal and happens **once** — later runs skip it.

Then it prints a line every 100 steps:

```
[stage0] 100/2000 mask=1.7184
[stage0] 200/2000 mask=1.6803
```

**Did it work?** At the end it prints a box like this:

```
==================================================================
[stage0] GATE 0 -- mask IoU (EMA weights, threshold 0.5)
  aggregate IoU : 0.6431   (gate: >= 0.55)
  per-image mean: 0.6180   worst frame: 0.3902
  frames        : 96  (0 with no drops in either)
  RESULT        : PASS
==================================================================
```

**`RESULT: PASS`** — good, go to step B.

**`RESULT: FAIL`** — it stops on purpose and does **not** create the file step B
needs, so you cannot accidentally waste days training on top of a bad start. Your
work is safe in `stage0_FAILED_GATE.pth`. Try this, in order:

1. Open the config, raise `steps:` from `2000` to `5000`, and run step A again.
2. If it still fails, re-run the dataset check from
   [step 6](#6-put-the-dataset-in-the-right-place) — a wrong `Blur` folder is the
   usual cause.
3. Still failing? Report the whole box. Do not continue to step B.

You can re-check the score at any time without retraining:

```
python -m dgrnet.tools.eval_gate0 --config dgrnet/configs/dgrnet_laptop_day.yaml --sweep
```

---

## 11. Step B — the main run (1–4 days)

This is the long one.

```
python -m dgrnet.train.stage1_pretrain --stage 1 --config dgrnet/configs/dgrnet_laptop_day.yaml
```

**Leave it running.** You can use the laptop for light things (browsing,
documents) but don't play games, edit video, or run anything else heavy — it
competes for the same graphics card and can crash the training.

To keep a copy of everything it prints, use this instead — recommended, because
it's what you'll send back at the end:

```
python -m dgrnet.train.stage1_pretrain --stage 1 --config dgrnet/configs/dgrnet_laptop_day.yaml > training_log.txt 2>&1
```

With that version the window will look frozen and print nothing. That's correct —
everything is going into `training_log.txt`. Open that file any time to check
progress.

---

## 12. Reading the output

You'll see two kinds of line.

**Progress lines**, every 25 steps:

```
[stage1] 500/25000 lr=2.94e-04  total=0.2461  char=0.0421  ssim=0.1902  aux=0.0388  mask=1.3122
```

- `500/25000` — how far along. This is the number to watch.
- `total` — the error. **Should trend down over hundreds of steps, but jumps
  around a lot between neighbouring lines.** That is normal and not a problem.
  Compare step 500 with step 5000, not step 500 with step 525.

**Score lines**, every 1000 steps — these are the ones that matter:

```
[stage1] VAL step 1000  psnr=21.4471  ssim=0.6810  lpips=0.3702  score=27.4008
[stage1] new best score 27.4008 -> stage1_best.pth
```

- `psnr` — **the main quality number. Higher is better.** Expect to start around
  19–22 and climb.
- `score` — the competition's combined number. Higher is better.
- `new best score` — it just saved the best model so far. Good.

**What healthy progress looks like:** `psnr` rising over the first several
thousand steps, then rising more and more slowly. It will not rise every single
time — going down a little then up again is normal.

**What to report immediately** (stop and ask):
- `psnr` is still below 20 after 8,000 steps
- any line contains `nan` or `inf`
- `score` gets worse for 5 validations in a row

---

## 13. Stopping and restarting

**To stop:** click the terminal window and press `Ctrl+C`. Wait a few seconds —
it saves before exiting and prints:

```
[stage1] interrupted at step 3,250 -- saved to stage1_latest.pth. Re-run the SAME command to continue.
```

**To continue:** run the exact same command again. It will print:

```
[stage1] RESUMED from runs/day_laptop/stage1_latest.pth at step 3,250
```

**If the laptop crashed or lost power:** same thing — run the same command. You
lose at most the last 250 steps (a few minutes).

**You can stop and restart as many times as you like.** Training overnight only,
or only while you're at work, is completely fine.

> ⚠️ Do not delete the `runs/` folder. That is where all your progress lives.

---

## 14. When it's finished

Step B ends on its own at step 25000 and prints:

```
[stage1] BEST score 30.8812 at step 24000 (psnr=26.6104 ssim=0.7891 lpips=0.2904) -> stage1_best.pth
```

Write down that line. **The trained model is `runs/day_laptop/stage1_best.pth`.**

### See what it actually does

Put a few raindrop photos in a folder called `my_photos`, then:

```
python -m dgrnet.infer.predict_cli --weights runs/day_laptop/stage1_best.pth --input my_photos --output restored --save-mask
```

The cleaned-up images appear in `restored/`. The `_mask.png` files show where the
model thinks the raindrops are — white = raindrop. Look at a few; it's the
quickest way to tell whether training worked.

Add `--tta` for the best possible quality. It is about 9× slower per image, so
use it on a handful, not the whole folder.

Then check whether it's good enough to continue to the optional second phase:

- **If the best `psnr` is 26.5 or above** — it passed. There is an optional Step C
  that improves it further; ask whoever gave you this task whether to run it. It
  is the same command with `--stage 2` and takes another 1–2 days.
- **If it's below 26.5** — stop. Do not run Step C. Report the number back; on
  this reduced laptop schedule, landing short is an expected outcome, not your
  mistake.

---

## 15. Things that go wrong

### "CUDA out of memory"

The most common problem. Your graphics card ran out of room.

Open `dgrnet/configs/dgrnet_laptop_day.yaml`, find `stage1_curriculum`, and for
**every** line: halve `micro_batch` and double `accum`.

```yaml
  - {until_step: 12000, patch: 128, micro_batch: 4, accum: 4}   # before
  - {until_step: 12000, patch: 128, micro_batch: 2, accum: 8}   # after
```

Save, then run the same command again — it resumes, you lose nothing.

> Halving one and doubling the other keeps the training identical; it just does
> the same work in smaller pieces. **Do not reduce `patch` to fix this** — that
> changes the training itself and makes the result worse.

If `micro_batch` is already 1 everywhere, also set `use_checkpoint: true` (it
should already be) and close every other program.

### "python is not recognised" / "command not found"

Python isn't on your PATH. Reinstall from [step 2](#2-install-python) and tick
*"Add python.exe to PATH"*.

### "No module named dgrnet"

You're in the wrong folder. Run `cd Desktop/DGRNet` first. Check with `dir`
(Windows) / `ls` (Mac) that you can see a folder called `dgrnet`.

### "FileNotFoundError: Dataset/Day_RainDrop_Train"

The dataset isn't where the code expects. Redo [step 6](#6-put-the-dataset-in-the-right-place)
and re-run the counting command there.

### `[RaindropClarity] 0 samples`

The folders exist but are empty, or nested one level too deep. Open
`Dataset/Day_RainDrop_Train/Drop/` — you should immediately see either image
files or numbered folders containing them.

### It's incredibly slow

Check step 8 again. If `GPU available: False` you're running on the processor,
which is 30–50× slower. That needs fixing, not waiting.

### Training crashed with a long red error

Copy the **last 40 lines** and report them. Then just re-run the command — it
resumes from the last save.

### The laptop went to sleep

Nothing is lost. Re-run the command. Then fix the sleep setting in
[section 1](#1-what-you-need-before-starting).

---

## 16. What to send back

When you're done, or if you get stuck, send:

1. **`training_log.txt`** — the full log (or a copy-paste of the terminal).
2. **`runs/day_laptop/stage1_best.pth`** — the trained model. It's ~120 MB, so
   use Google Drive or WeTransfer, not email.
3. **The final `BEST score` line.**
4. **Your GPU name and memory** from [step 8](#8-find-out-if-you-have-a-usable-graphics-card).
5. Any settings you changed in the config file.

---

## Quick reference

```
cd Desktop/DGRNet                     # always start here

# check install
python tests/run_all.py

# step A, once, ~1 hour
python -m dgrnet.train.stage1_pretrain --stage 0 --config dgrnet/configs/dgrnet_laptop_day.yaml

# step B, the long one -- re-run this exact line to resume after any interruption
python -m dgrnet.train.stage1_pretrain --stage 1 --config dgrnet/configs/dgrnet_laptop_day.yaml > training_log.txt 2>&1
```

| Where things are | |
|---|---|
| Your settings | `dgrnet/configs/dgrnet_laptop_day.yaml` |
| Progress + models | `runs/day_laptop/` |
| Best model so far | `runs/day_laptop/stage1_best.pth` |
| Resume point | `runs/day_laptop/stage1_latest.pth` |
| The log | `training_log.txt` |

**If you are unsure about anything, stop and ask before changing something.**
Re-running a command is always safe. Deleting files is not.
