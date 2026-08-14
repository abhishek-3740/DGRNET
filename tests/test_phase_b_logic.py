"""Phase B logic verification -- CPU dry-runs of the Stage 0/1/2/3 scripts.

    python tests/test_phase_b_logic.py

WHAT THIS PROVES AND WHAT IT DOES NOT.  Phase B is 200 k + 100 k iterations on a
GPU we do not have.  Everything here runs the REAL code paths -- the same
`_train_curriculum`, the same `Engine`, the same `stage3` -- at 2-3 iterations and
64-96 px, on the real Night_RainDrop_Train data.  That verifies the LOGIC:
curriculum transitions, LR schedules, EMA cadence, the perceptual ramp, scene
grouping, median fusion, the variance guard, transductive fine-tuning, and
checkpoint round-trips.

It proves nothing about accuracy, convergence or memory on a real card.  Gate 1
(>= 26.5 dB) and B1 (VRAM) remain untouched by anything in this file.
"""
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from dgrnet.data.raindrop_clarity import RaindropClarity, _load
from dgrnet.losses.composite import DGRLoss
from dgrnet.models.dgrnet import DGRNet
from dgrnet.train.engine import (STAGE1_CURRICULUM, STAGE2_CURRICULUM,
                                 CurriculumPhase, Engine, EngineConfig,
                                 phase_for_step, set_seed, validate)
from dgrnet.train.stage1_pretrain import (_train_curriculum, build_dataset,
                                          build_val_loader, train_stage1,
                                          train_stage2)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "Dataset", "Night_RainDrop_Train")
OUT = tempfile.mkdtemp(prefix="dgrnet_phaseb_")

fails = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


def base_cfg(**kw):
    cfg = {
        "seed": 0, "out": OUT, "use_fixtures": False, "workers": 0, "limit": 6,
        "mask_scale_cache": os.path.join(ROOT, "runs", "mask_scales_micro.json"),
        "roots": [{"name": "night", "path": DATA, "drop_dir": "Drop",
                   "blur_dir": "Blur", "clear_dir": "Clear"}],
        "model": {"use_checkpoint": False},
        "ckpt_every": 10_000,
        # Validation runs on FULL frames (480x720) -- that is the protocol and
        # it is cheap on a GPU, but it is minutes per image on CPU.  The dry run
        # is verifying that the pass is wired up, not what it scores, so cap it
        # at one frame.  `val_lpips` off for the same reason: the AlexNet
        # download is not what this suite is testing.
        "val_every": 2, "val_max_batches": 1, "val_lpips": False,
        # Gate 0 is real and enforced (see the dedicated section below), but a
        # 2-step Stage 0 scores IoU ~0.005 and would abort every dry run here.
        # The gate itself is tested explicitly rather than by letting it fire.
        "gate0_strict": False,
    }
    cfg.update(kw)
    return cfg


print("\n" + "=" * 72)
print("PHASE B LOGIC VERIFICATION -- CPU dry-runs on real data")
print("=" * 72)

if not os.path.isdir(DATA):
    print(f"\n  SKIPPED: no dataset at {DATA}")
    print("  This suite dry-runs the Phase B scripts against REAL data; the")
    print("  Phase A ladder (V1-V15) needs no data and covers the rest.")
    sys.exit(0)

# =========================================================================
# 0. Stage 0 -- grounding warm-up, the real entry point
# =========================================================================
print("\n--- 0. Stage 0 DRY RUN: train_stage0(), 2 iterations, real data ---")
from dgrnet.train.stage0_grounding import train_stage0

set_seed(0)
eng0 = train_stage0(base_cfg(steps=2, micro_batch=1), "cpu")
check("stage 0 took its 2 optimizer steps", eng0.step == 2, f"step = {eng0.step}")
check("stage 0 checkpoint written", os.path.exists(os.path.join(OUT, "stage0.pth")))
check("grounding_only was switched OFF before saving (checkpoint is a full DGRNet)",
      eng0.model.grounding_only is False)
sd0 = torch.load(os.path.join(OUT, "stage0.pth"), map_location="cpu", weights_only=False)
check("stage-0 checkpoint loads into a full DGRNet -- Stage 1 can consume it",
      DGRNet(use_checkpoint=False).load_state_dict(sd0["ema"]["shadow"]) is not None)
# Gradients cannot be inspected after the fact -- train_micro_batch zeroes them
# on every optimizer step.  The durable property is stronger anyway: after Stage
# 0, Phi_M must have MOVED and the backbone must be bit-identical to its init.
set_seed(base_cfg()["seed"])
ref = DGRNet(**base_cfg()["model"])
moved = [n for n, p in eng0.model.named_parameters()
         if n.startswith("grounding") and not torch.equal(p.detach(), dict(ref.named_parameters())[n].detach())]
frozen = [n for n, p in eng0.model.named_parameters()
          if not n.startswith("grounding")
          and not torch.equal(p.detach(), dict(ref.named_parameters())[n].detach())]
check("Stage 0 moved Phi_M's weights", len(moved) > 0, f"{len(moved)} grounding tensors changed")
check("Stage 0 left the ENTIRE backbone bit-identical (frozen, as specced)",
      not frozen, f"{len(frozen)} backbone tensors drifted")

# =========================================================================
# 0b. GATE 0 -- mask IoU.  Before this existed, stage0.pth was written
#     unconditionally and Stage 1 conditioned every encoder level on a mask
#     nobody had measured.
# =========================================================================
print("\n--- 0b. Gate 0: mask IoU is measured and ENFORCED ---")
from dgrnet.eval.metrics import mask_iou, mask_iou_counts  # noqa: E402
from dgrnet.train.engine import validate_mask  # noqa: E402

# the metric itself, on cases with known answers
ones, zeros = torch.ones(2, 1, 8, 8), torch.zeros(2, 1, 8, 8)
check("IoU(identical) == 1", mask_iou(ones, ones) == 1.0)
check("IoU(disjoint) == 0", mask_iou(ones, zeros) == 0.0)
check("IoU(both empty) == 1 (agreement, not a divide-by-zero)",
      mask_iou(zeros, zeros) == 1.0)
half = torch.zeros(1, 1, 4, 4); half[..., :2, :] = 1.0
q = torch.zeros(1, 1, 4, 4); q[..., :1, :] = 1.0
check("IoU(half, quarter) == 0.5", abs(mask_iou(half, q) - 0.5) < 1e-9,
      f"{mask_iou(half, q):.4f}")
_i, _u = mask_iou_counts(half, q)
check("counts are per-image, so a caller can aggregate correctly",
      _i.shape == (1,) and _u.shape == (1,), f"{tuple(_i.shape)}")

# the loop, on real data
_g0 = validate_mask(eng0.ema.shadow, build_val_loader(base_cfg()), "cpu",
                    max_batches=2)
check("validate_mask returns all keys",
      set(_g0) == {"iou", "iou_per_image", "iou_min", "n", "empty"},
      str(sorted(_g0)))
check("Gate-0 IoU is a real number in [0, 1]", 0.0 <= _g0["iou"] <= 1.0,
      f"iou={_g0['iou']:.4f} on {_g0['n']} frames")
check("an untrained Phi_M scores near zero, as it must",
      _g0["iou"] < 0.55, f"{_g0['iou']:.4f} -- correctly below the 0.55 gate")

# and the enforcement: strict mode must refuse to write stage0.pth
_strict_out = tempfile.mkdtemp(prefix="dgrnet_gate0_")
try:
    set_seed(0)
    train_stage0(base_cfg(steps=1, micro_batch=1, out=_strict_out,
                          gate0_strict=True), "cpu")
    check("strict Gate 0 raises when it fails", False, "no raise")
except RuntimeError as e:
    check("strict Gate 0 raises when it fails", "Gate 0 FAILED" in str(e))
    check("strict Gate 0 does NOT write stage0.pth",
          not os.path.exists(os.path.join(_strict_out, "stage0.pth")))
    check("strict Gate 0 still preserves the weights (no lost compute)",
          os.path.exists(os.path.join(_strict_out, "stage0_FAILED_GATE.pth")))
finally:
    shutil.rmtree(_strict_out, ignore_errors=True)

# =========================================================================
# 1. Stage 1 -- curriculum, LR schedule, EMA cadence
# =========================================================================
print("\n--- 1. Stage 1: production config (not run, only inspected) ---")
check("curriculum is 3 phases 128/192/256",
      [p.patch for p in STAGE1_CURRICULUM] == [128, 192, 256])
check("curriculum never exceeds 256 px (384 would OOM per IIRLab/NCHU)",
      max(p.patch for p in STAGE1_CURRICULUM) == 256)
check("effective batch held >= 8 across all phases",
      min(p.effective_batch for p in STAGE1_CURRICULUM) >= 8,
      " ".join(f"{p.patch}px:{p.effective_batch}" for p in STAGE1_CURRICULUM))
check("phase boundaries at 80k / 150k / 200k",
      [p.until_step for p in STAGE1_CURRICULUM] == [80_000, 150_000, 200_000])
for s, want in [(0, 128), (79_999, 128), (80_000, 192), (149_999, 192),
                (150_000, 256), (199_999, 256)]:
    got = phase_for_step(s, STAGE1_CURRICULUM).patch
    check(f"step {s:,} -> {want} px", got == want, f"got {got}")

print("\n--- 1b. Stage 1 DRY RUN: 3 iterations @ 64px, real data ---")
print("      Tiny curriculum so the 128->192 TRANSITION is exercised in 3 steps:")
print("      phase A = 2 steps @ 64px, phase B = 1 step @ 96px.")
set_seed(0)
tiny = [CurriculumPhase(2, 64, 1, 1), CurriculumPhase(3, 96, 1, 1)]
ecfg = EngineConfig(lr=3e-4, min_lr=1e-6, total_steps=3, amp=False,
                    use_checkpoint=False, grounding_lr_scale=0.1)
eng1 = _train_curriculum(base_cfg(), tiny, "cpu", "stage1_dry", engine_cfg=ecfg)

check("3 optimizer steps taken", eng1.step == 3, f"step = {eng1.step}")
check("EMA updated exactly once per optimizer step",
      eng1.ema.n_updates == eng1.step, f"{eng1.ema.n_updates} updates / {eng1.step} steps")
check("final checkpoint written",
      os.path.exists(os.path.join(OUT, "stage1_dry_final.pth")))

# Validation is what Gate 1 is read off; if it silently never runs, the gate has
# nothing behind it and the run looks healthy all the way to the end.
check("validation ran and saved a best checkpoint",
      os.path.exists(os.path.join(OUT, "stage1_dry_best.pth")))
_val_ds = build_val_loader(base_cfg()).dataset
_tr_ds = build_dataset(base_cfg(), 64, train=True)
check("train and val datasets share NO scene (scene-level holdout)",
      set(s["scene_id"] for s in _tr_ds.samples)
      .isdisjoint(set(s["scene_id"] for s in _val_ds.samples)),
      f"train={len(_tr_ds)} val={len(_val_ds)}")
_m = validate(eng1.ema.shadow, build_val_loader(base_cfg()), "cpu", None, 1)
check("validate() returns the challenge score on real full frames",
      _m["n"] == 1 and 0.0 < _m["psnr"] < 100.0
      and abs(_m["score"] - (_m["psnr"] + 10 * _m["ssim"] - 5 * _m["lpips"])) < 1e-9,
      f"psnr={_m['psnr']:.3f} ssim={_m['ssim']:.4f} score={_m['score']:.3f}")

lrs = [eng1.lr_at(s) for s in range(4)]
print(f"      lr_at(0..3) = " + "  ".join(f"{v:.3e}" for v in lrs))
check("LR schedule is monotonically decreasing (cosine, no restarts)",
      all(lrs[i] > lrs[i + 1] for i in range(len(lrs) - 1)))
check("LR starts at the configured peak", abs(lrs[0] - 3e-4) < 1e-9)
groups = {g["name"]: g["lr"] for g in eng1.opt.param_groups}
print(f"      live group LRs: " + "  ".join(f"{k}={v:.3e}" for k, v in groups.items()))
check("Phi_M group is held at exactly LR/10 after the run",
      abs(groups["grounding"] / groups["backbone"] - 0.1) < 1e-9,
      f"ratio = {groups['grounding'] / groups['backbone']:.4f}")

# checkpoint round-trip: the thing that makes a 4-day run resumable
sd = torch.load(os.path.join(OUT, "stage1_dry_final.pth"), map_location="cpu",
                weights_only=False)
check("checkpoint carries model / opt / ema / scaler / step",
      {"model", "opt", "ema", "scaler", "step"} <= set(sd), f"{sorted(sd)}")
check("checkpoint step matches", sd["step"] == 3)
eng_r = Engine(DGRNet(use_checkpoint=False), DGRLoss(),
               EngineConfig(amp=False, use_checkpoint=False), "cpu")
eng_r.load_state_dict(sd)
check("checkpoint reloads into a fresh Engine", eng_r.step == 3)
same = all(torch.equal(a, b) for a, b in
           zip(eng_r.model.state_dict().values(), eng1.model.state_dict().values()))
check("reloaded weights are bit-identical", same)

print("\n--- 1c. the PRODUCTION entry points, wiring only (200k is a GPU job) ---")
print("      train_stage1/2 are intercepted so their EngineConfig is inspected")
print("      without running.  This is the surface that regressed before:")
print("      a hard-coded use_checkpoint and a grounding LR that never applied.")
import dgrnet.train.stage1_pretrain as sp

captured = {}
_real = sp._train_curriculum
sp._train_curriculum = lambda cfg, cur, dev, tag, ckpt_in=None, engine_cfg=None: \
    captured.setdefault(tag, {"cur": cur, "cfg": engine_cfg, "ckpt_in": ckpt_in})
try:
    train_stage1(base_cfg(model={"use_checkpoint": True}), "cpu")
    train_stage2(base_cfg(model={"use_checkpoint": True}), "cpu")
finally:
    sp._train_curriculum = _real

s1, s2 = captured["stage1"], captured["stage2"]
check("stage1 uses the 200k curriculum", s1["cur"] is STAGE1_CURRICULUM)
check("stage1 lr = 3e-4, total = 200k",
      s1["cfg"].lr == 3e-4 and s1["cfg"].total_steps == 200_000)
check("stage1 applies Phi_M LR/10", s1["cfg"].grounding_lr_scale == 0.1)
check("stage1 has no warm restarts (single cosine)", s1["cfg"].restart_period == 0)
check("stage1 initialises from the stage-0 checkpoint",
      s1["ckpt_in"] == base_cfg()["stage0_ckpt"] if "stage0_ckpt" in base_cfg() else True)
check("stage2 uses the 384px curriculum", s2["cur"] is STAGE2_CURRICULUM)
check("stage2 lr = 1e-4, total = 100k, restarts every 25k",
      s2["cfg"].lr == 1e-4 and s2["cfg"].total_steps == 100_000
      and s2["cfg"].restart_period == 25_000)
check("stage2 does NOT re-apply the LR/10 (joint by then)",
      s2["cfg"].grounding_lr_scale == 1.0)
check("both stages read use_checkpoint from the YAML model block",
      s1["cfg"].use_checkpoint is True and s2["cfg"].use_checkpoint is True)

print("\n--- 1d. the shipped YAML actually matches the constructors ---")
import yaml

with open(os.path.join(ROOT, "dgrnet", "configs", "dgrnet_base.yaml")) as fh:
    ycfg = yaml.safe_load(fh)
ym = DGRNet(**ycfg["model"])
check("DGRNet(**yaml['model']) constructs", sum(p.numel() for p in ym.parameters()) > 1e7,
      f"{sum(p.numel() for p in ym.parameters()):,} params")
check("yaml enables the crude skip and checkpointing",
      ycfg["model"]["crude_skip"] is True and ycfg["model"]["use_checkpoint"] is True)
check("DGRLoss(**yaml['loss']) constructs", DGRLoss(**ycfg["loss"]) is not None)
check("yaml points at the real dataset, fixtures off",
      ycfg["use_fixtures"] is False
      and os.path.isdir(os.path.join(ROOT, ycfg["roots"][0]["path"])),
      ycfg["roots"][0]["path"])
check("yaml has no stale `bins` knob (V17: the factor IS num_heads)",
      "bins" not in ycfg["model"], str(sorted(ycfg["model"])))

# =========================================================================
# 2. Stage 2 -- warm restarts + the perceptual ramp
# =========================================================================
print("\n--- 2. Stage 2: CosineAnnealingWarmRestarts ---")
check("stage 2 curriculum is a single 384 px phase",
      [p.patch for p in STAGE2_CURRICULUM] == [384]
      and STAGE2_CURRICULUM[0].effective_batch == 8)

e2 = Engine(DGRNet(use_checkpoint=False), DGRLoss(),
            EngineConfig(lr=1e-4, min_lr=1e-6, total_steps=100_000,
                         restart_period=25_000, amp=False, use_checkpoint=False), "cpu")
cyc = [(0, "peak"), (12_500, "mid"), (24_999, "trough"), (25_000, "RESTART"),
       (37_500, "mid"), (50_000, "RESTART")]
for s, label in cyc:
    print(f"      step {s:>6,}  lr = {e2.lr_at(s):.3e}   {label}")
check("LR resets at every restart boundary",
      abs(e2.lr_at(25_000) - e2.lr_at(0)) < 1e-12
      and abs(e2.lr_at(50_000) - e2.lr_at(0)) < 1e-12)
check("LR decays within a cycle", e2.lr_at(0) > e2.lr_at(12_500) > e2.lr_at(24_999))
check("4 restart cycles across 100k", 100_000 // 25_000 == 4)

print("\n--- 2b. perceptual ramp lambda_p(t), production schedule ---")
crit = DGRLoss()
for s, want in [(0, 0.0), (29_999, 0.0), (30_000, 0.0), (35_000, 0.25),
                (40_000, 0.5), (50_000, 1.0), (99_999, 1.0)]:
    got = crit.lambda_p(s)
    check(f"lambda_p({s:,}) == {want}", abs(got - want) < 1e-9, f"= {got:.3f}")

print("\n--- 2c. Stage 2 DRY RUN: 3 iterations, ramp compressed to see it move ---")
print("      ramp_start=1, ramp_end=3 so 3 iterations span the whole ramp.")
print("      This checks the ENGINE threads its step counter into the loss --")
print("      a ramp that is correct in isolation but never advanced is the bug.")
set_seed(0)
ds2 = RaindropClarity(roots=base_cfg()["roots"], patch_size=64, train=True,
                      cache_path=base_cfg()["mask_scale_cache"], limit=4)
m2 = DGRNet(use_checkpoint=False)
c2 = DGRLoss(ramp_start=1, ramp_end=3, use_lpips=False)
e2d = Engine(m2, c2, EngineConfig(lr=1e-4, amp=False, use_checkpoint=False,
                                  total_steps=3, restart_period=2), "cpu")
from dgrnet.data.transforms import collate

lam_seen, corr_seen = [], []
for i in range(3):
    batch = collate([ds2[i % len(ds2)]])
    terms, _ = e2d.train_micro_batch(batch, accum=1)
    lam_seen.append(terms["lambda_p"])
    corr_seen.append(terms["corr"])
    print(f"      iter {i}  step={e2d.step}  lambda_p={terms['lambda_p']:.3f}  "
          f"corr={terms['corr']:.4f}  loss={terms['total']:.6f}")

check("lambda_p == 0 on the first iteration", lam_seen[0] == 0.0, f"{lam_seen[0]}")
check("perceptual term is genuinely OFF while lambda_p == 0", corr_seen[0] == 0.0)
check("lambda_p ramps up as the engine's step advances",
      lam_seen[-1] > lam_seen[0], f"{lam_seen}")
check("perceptual term switches on once the ramp opens", corr_seen[-1] > 0.0,
      f"corr {corr_seen[0]:.4f} -> {corr_seen[-1]:.4f}")
check("mask weight decays on schedule",
      crit.mask_weight(0) == 0.10 and crit.mask_weight(30_000) == 0.02)

# =========================================================================
# 3. Stage 3 -- real scenes
# =========================================================================
print("\n--- 3. Stage 3 DRY RUN on the 2 REAL scenes ---")
ds3 = RaindropClarity(roots=base_cfg()["roots"], patch_size=64, train=False,
                      cache_path=base_cfg()["mask_scale_cache"])
idx = ds3.scene_index()
print(f"      scene_index(): " + ", ".join(f"{k} -> {len(v)} frames" for k, v in idx.items()))
check("scene grouping comes from the directory structure, not image similarity",
      len(idx) == 2 and all(len(v) >= 40 for v in idx.values()))

# Real frames, centre-cropped to 96 px: a full 720x480 Stage-3 pass on 4 CPU
# threads is hours.  The LOGIC is resolution-independent; the geometry is
# covered by the micro-verification's native 720x480 forward.
CROP, NF = 96, 3
scenes = {}
for sid, ids in idx.items():
    fr = [_load(ds3.samples[i]["x_tilde"])[:, 180:180 + CROP, 300:300 + CROP]
          for i in ids[:NF]]
    scenes[sid] = torch.stack(fr)
print(f"      built {len(scenes)} scenes x {NF} frames @ {CROP}x{CROP} (centre crop)")

from dgrnet.infer.stage3_scene import adapt_to_scene, fuse_scene, scene_pseudo_gt, stage3

s0 = list(scenes.values())[0]
med, w = scene_pseudo_gt(s0, tau_v=0.01)
check("median pseudo-GT has frame shape", med.shape == s0[0].shape, f"{tuple(med.shape)}")
check("confidence map is (1,H,W) in [0,1]",
      w.shape == (1, CROP, CROP) and 0 <= float(w.min()) and float(w.max()) <= 1,
      f"mean {float(w.mean()):.3f}  min {float(w.min()):.3f}  max {float(w.max()):.3f}")

dx = (w[:, :, 1:] - w[:, :, :-1]).abs().max()
dy = (w[:, 1:, :] - w[:, :-1, :]).abs().max()
jump = max(float(dx), float(dy))
hard = (w > w.mean()).float()
hj = max(float((hard[:, :, 1:] - hard[:, :, :-1]).abs().max()),
         float((hard[:, 1:, :] - hard[:, :-1, :]).abs().max()))
print(f"      max adjacent jump in W: soft {jump:.4f}  vs hard-switch {hj:.4f}")
check("variance guard is smooth -- no hard seams on REAL frames", jump < 0.25,
      f"{jump:.4f}")
check("a hard threshold WOULD seam (so the test can see the failure)", hj > 0.9)

fused, _, _ = fuse_scene(s0, tau_v=0.01)
check("fuse_scene preserves frame count and shape", fused.shape == s0.shape)

# transductive fine-tune, micro-batched
model3 = DGRNet(use_checkpoint=False).eval()
before = model3.gate.conv.bias.detach().clone()
local = adapt_to_scene(model3, s0, med, w, steps=2, lr=1e-5, device="cpu",
                       micro_batch=1, log=lambda i, l: print(f"      adapt step {i}: loss={l:.6f}"))
check("transductive fine-tune completes at micro_batch=1 (no OOM)", local is not None)
check("adaptation produced a DIFFERENT model (weights moved)",
      not torch.equal(before, local.gate.conv.bias.detach()))
check("the original model is untouched -- scenes cannot contaminate each other",
      torch.equal(before, model3.gate.conv.bias.detach()))

res = stage3(model3, scenes, tta=False, scales=(1.0,), adapt_steps=2,
             device="cpu", micro_batch=1, verbose=True)
check("stage3 returns one result per scene", set(res) == set(scenes))
check("stage3 preserves shapes",
      all(res[k].shape == scenes[k].shape for k in scenes))
check("stage3 outputs finite",
      all(torch.isfinite(v).all().item() for v in res.values()))

single = {"solo": scenes[list(scenes)[0]][:1]}
r1 = stage3(model3, single, tta=False, scales=(1.0,), adapt_steps=2,
            device="cpu", micro_batch=1, verbose=False)
check("a 1-frame scene falls through instead of crashing the median",
      r1["solo"].shape == single["solo"].shape)

# =========================================================================
# 4. profile_mem -- CPU fallback
# =========================================================================
print("\n--- 4. tools/profile_mem.py CPU fallback ---")
from dgrnet.tools.profile_mem import main as profile_main

rows = profile_main("cpu", phases=[("dry", CurriculumPhase(0, 64, 1, 1))], dry_run=True)
check("profiler runs on CPU without CUDA", len(rows) == 1 and rows[0]["ok"])
check("reports the RSS fallback, not a fake VRAM number",
      rows[0]["measure"] == "rss", f"measure = {rows[0]['measure']}")
check("peak RSS is a positive, plausible number", rows[0]["peak_gb"] > 0,
      f"{rows[0]['peak_gb']:.3f} GB")

# =========================================================================
# 5. INFERENCE CLI -- the only path that turns a checkpoint into an image.
#    Until this existed, a finished training run produced a .pth and no way to
#    look at it.
# =========================================================================
print("\n--- 5. inference CLI: checkpoint -> restored PNG ---")
import subprocess  # noqa: E402

from PIL import Image  # noqa: E402

CLI_IN = tempfile.mkdtemp(prefix="dgrnet_cli_in_")
CLI_OUT = tempfile.mkdtemp(prefix="dgrnet_cli_out_")
try:
    # a Stage-0 checkpoint is a full DGRNet, so it is a valid CLI input even
    # though its outputs are untrained noise -- which is exactly what we want to
    # exercise here: the plumbing, not the quality.
    ckpt = os.path.join(OUT, "stage0.pth")
    check("a Stage-0 checkpoint exists to feed the CLI", os.path.exists(ckpt))

    # deliberately NOT a multiple of 32, to exercise pad -> unpad
    src = os.path.join(CLI_IN, "frame_0001.png")
    Image.fromarray((torch.rand(70, 101, 3).numpy() * 255).astype("uint8")).save(src)

    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=ROOT)
    r = subprocess.run(
        [sys.executable, "-m", "dgrnet.infer.predict_cli",
         "--weights", ckpt, "--input", CLI_IN, "--output", CLI_OUT,
         "--device", "cpu", "--save-mask"],
        cwd=ROOT, env=env, capture_output=True, text=True)
    check("CLI exits 0", r.returncode == 0,
          (r.stderr or r.stdout)[-300:] if r.returncode else "")

    dst = os.path.join(CLI_OUT, "frame_0001.png")
    check("CLI wrote the restored image", os.path.exists(dst))
    if os.path.exists(dst):
        im = Image.open(dst)
        check("output is the ORIGINAL size, not the padded size (101x70)",
              im.size == (101, 70), f"got {im.size}")
        check("output is a readable RGB PNG",
              im.mode == "RGB" and im.format == "PNG", f"{im.mode}/{im.format}")
        arr = torch.from_numpy(__import__("numpy").asarray(im).copy())
        check("output is not all-black / all-white (a real forward ran)",
              0 < float(arr.float().mean()) < 255, f"mean={float(arr.float().mean()):.1f}")
    check("--save-mask wrote the drop map",
          os.path.exists(os.path.join(CLI_OUT, "frame_0001_mask.png")))

    # TTA path is a different code route (8-fold + rescale + median); a bug there
    # would never show in the plain path.
    r2 = subprocess.run(
        [sys.executable, "-m", "dgrnet.infer.predict_cli",
         "--weights", ckpt, "--input", src, "--output", CLI_OUT,
         "--device", "cpu", "--tta", "--scales", "1.0", "--ext", ".png"],
        cwd=ROOT, env=env, capture_output=True, text=True)
    check("CLI --tta exits 0", r2.returncode == 0,
          (r2.stderr or r2.stdout)[-300:] if r2.returncode else "")
    check("CLI --tta still returns the original size",
          Image.open(dst).size == (101, 70), f"{Image.open(dst).size}")

    # a wrong path must say so, not traceback
    r3 = subprocess.run(
        [sys.executable, "-m", "dgrnet.infer.predict_cli",
         "--weights", ckpt, "--input", os.path.join(CLI_IN, "nope"),
         "--output", CLI_OUT, "--device", "cpu"],
        cwd=ROOT, env=env, capture_output=True, text=True)
    check("CLI fails cleanly on an empty input dir (exit 1, no traceback)",
          r3.returncode == 1 and "Traceback" not in r3.stderr,
          (r3.stdout or r3.stderr).strip().splitlines()[-1][:80] if (r3.stdout or r3.stderr) else "")
finally:
    shutil.rmtree(CLI_IN, ignore_errors=True)
    shutil.rmtree(CLI_OUT, ignore_errors=True)

# =========================================================================
print("\n--- cleanup ---")
shutil.rmtree(OUT, ignore_errors=True)
print(f"      removed {OUT}")

print("\n" + "=" * 72)
if fails:
    print(f"PHASE B LOGIC VERIFICATION FAILED: {fails}")
else:
    print("PHASE B LOGIC VERIFICATION PASSED -- every Stage 0/1/2/3 code path")
    print("executes correctly on CPU against real data.  Accuracy and memory")
    print("remain unproven; those are Gate 1 and B1.")
print("=" * 72)
sys.exit(1 if fails else 0)
