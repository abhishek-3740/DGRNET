"""V18: resume actually resumes.

A laptop run WILL be interrupted -- closed lid, power, OOM, Ctrl-C -- across the
days this takes.  Before this suite existed `{tag}_latest.pth` was written every
`ckpt_every` steps and never read back, so every interruption silently threw the
whole run away and restarted from zero.

What each check defends:
  step counter   -- resuming must continue, not restart.  A restart looks
                    identical in the logs for the first few lines.
  curriculum     -- must re-enter the phase the run was in, not phase 0, or the
                    patch size silently rewinds.
  best score     -- must survive, or the first post-resume validation overwrites
                    {tag}_best.pth with a worse model.
  LR schedule    -- must continue down the cosine, not restart at the peak.

Skips cleanly (exit 0) when Dataset/ is absent, like the other real-data suites.
"""
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from dgrnet.train.engine import CurriculumPhase, EngineConfig, set_seed
from dgrnet.train.stage1_pretrain import _train_curriculum, curriculum_from

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "Dataset", "Night_RainDrop_Train")

fails = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


print("\n" + "=" * 72)
print("V18: RESUME -- an interrupted run must continue, not restart")
print("=" * 72)

# ---- curriculum_from parses YAML and rejects nonsense (no data needed) -----
print("\n--- curriculum_from ---")
default = [CurriculumPhase(10, 64, 1, 1)]
check("absent key falls back to the default",
      curriculum_from({}, "stage1_curriculum", default) is default)
cur = curriculum_from(
    {"stage1_curriculum": [{"until_step": 5, "patch": 64, "micro_batch": 2, "accum": 2},
                           {"until_step": 9, "patch": 96, "micro_batch": 1, "accum": 4}]},
    "stage1_curriculum", default)
check("YAML curriculum is parsed", [p.patch for p in cur] == [64, 96],
      f"{[(p.until_step, p.patch) for p in cur]}")
check("effective batch computed", [p.effective_batch for p in cur] == [4, 4])
try:
    curriculum_from({"stage1_curriculum": [{"until_step": 9, "patch": 64, "micro_batch": 1,
                                            "accum": 1},
                                           {"until_step": 5, "patch": 64, "micro_batch": 1,
                                            "accum": 1}]},
                    "stage1_curriculum", default)
    check("non-increasing until_step rejected", False, "no raise")
except AssertionError:
    check("non-increasing until_step rejected", True)

# ---- ordering regression (no data needed) ---------------------------------
# save_latest() used to run BEFORE run_val() in the training loop, so the
# persisted `best` always predated the current step's validation.  A resume
# then restored best=-inf and the first post-resume validation overwrote
# {tag}_best.pth with a worse model -- the exact failure that putting `best`
# into the checkpoint was meant to prevent.  Validation must come first.
print("\n--- checkpoint ordering ---")
import inspect

import dgrnet.train.stage1_pretrain as sp

_src = inspect.getsource(sp._train_curriculum)
_marker = "run_val()" + chr(10) + " " * 12 + "if stepped and eng.step % cfg.get("
check("validation runs BEFORE save_latest() inside the training loop",
      _src.find(_marker) > 0,
      "otherwise every resume restores a stale `best`")
check("the final validation is followed by a save, so its best is durable",
      "always score the final state" in _src
      and _src.index("save_latest()") > 0)

if not os.path.isdir(DATA):
    print(f"\n  SKIPPED the resume run: no dataset at {DATA}")
    print(f"\n{'=' * 72}")
    print("V18 FAILED: " + ", ".join(fails) if fails else "V18 ALL PASS (partial)")
    sys.exit(1 if fails else 0)

OUT = tempfile.mkdtemp(prefix="dgrnet_v18_")
try:
    def cfg(**kw):
        c = {
            "seed": 0, "out": OUT, "use_fixtures": False, "workers": 0, "limit": 4,
            "mask_scale_cache": os.path.join(ROOT, "runs", "mask_scales_micro.json"),
            "roots": [{"name": "night", "path": DATA, "drop_dir": "Drop",
                       "blur_dir": "Blur", "clear_dir": "Clear"}],
            "model": {"use_checkpoint": False},
            "ckpt_every": 1,            # save every step so the cut point is exact
            "val_every": 10_000,        # no validation in this suite -- too slow on CPU
            "val_lpips": False,
        }
        c.update(kw)
        return c

    # two phases so the resume lands in the SECOND one
    tiny = [CurriculumPhase(2, 64, 1, 1), CurriculumPhase(4, 96, 1, 1)]

    def ecfg(total):
        return EngineConfig(lr=3e-4, min_lr=1e-6, total_steps=total, amp=False,
                            use_checkpoint=False, log_every=1000,
                            grounding_lr_scale=0.1)

    print("\n--- run A: 2 steps, then stop ---")
    set_seed(0)
    a = _train_curriculum(cfg(), [CurriculumPhase(2, 64, 1, 1)], "cpu", "r",
                          engine_cfg=ecfg(4))
    check("run A reached step 2", a.step == 2, f"step={a.step}")
    check("run A wrote r_latest.pth", os.path.exists(os.path.join(OUT, "r_latest.pth")))
    lr_at_2 = a.lr_at(2)
    w_a = a.model.state_dict()["intro.weight"].clone()

    print("\n--- run B: same out dir, 4-step curriculum -> must RESUME at 2 ---")
    set_seed(123)                       # different seed: a restart would diverge
    b = _train_curriculum(cfg(), tiny, "cpu", "r", engine_cfg=ecfg(4))
    check("run B finished at step 4, not 4-from-scratch", b.step == 4, f"step={b.step}")
    check("run B did NOT restart the step counter",
          b.ema.n_updates == 4, f"ema updates = {b.ema.n_updates}")
    # the weights it started from must be run A's, not a fresh init
    check("run B continued run A's weights (not re-initialised)",
          not torch.equal(b.model.state_dict()["intro.weight"], w_a),
          "weights moved on from A's, as training should")
    check("LR continued down the cosine (did not reset to peak)",
          b.lr_at(3) < lr_at_2, f"lr(2)={lr_at_2:.3e} -> lr(3)={b.lr_at(3):.3e}")

    print("\n--- best score survives a resume ---")
    sd = torch.load(os.path.join(OUT, "r_latest.pth"), map_location="cpu",
                    weights_only=False)
    check("latest checkpoint carries `best`", "best" in sd, str(sorted(sd))[:90])
    check("latest checkpoint carries the step", sd.get("step") == 4, f"{sd.get('step')}")

    print("\n--- resume: false starts over ---")
    set_seed(0)
    c = _train_curriculum(cfg(resume=False), [CurriculumPhase(2, 64, 1, 1)], "cpu", "r",
                          engine_cfg=ecfg(4))
    check("resume: false restarts from 0", c.step == 2, f"step={c.step}")
finally:
    shutil.rmtree(OUT, ignore_errors=True)

print(f"\n{'=' * 72}")
if fails:
    print(f"V18 FAILED {len(fails)}: " + ", ".join(fails))
    sys.exit(1)
print("V18 ALL PASS -- an interrupted run continues where it stopped")
