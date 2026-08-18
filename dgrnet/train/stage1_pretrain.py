"""
Stage 0 / 1 / 2 training entry points.  Plan step A9, spec §3.

    Stage 0  10k it.  grounding warm-up      gate: mask IoU >= 0.55
    Stage 1 200k it.  curriculum 128/192/256 gate: >= 26.5 dB EMA, no TTA
    Stage 2 100k it.  384px, cosine restarts gate: >= 27.3 dB, LPIPS <= 0.30

All three are Phase B (GPU).  They are written and importable now so that
nothing is left to author under time pressure once hardware arrives, and so the
config surface is testable on CPU.
"""
from __future__ import annotations

import argparse
import os
from typing import Optional

import torch
from torch.utils.data import DataLoader

from ..data.raindrop_clarity import FixtureDataset, RaindropClarity
from ..data.uav_rain1k import UAVRain1k
from ..data.transforms import collate
from ..eval.metrics import LPIPSMetric
from ..losses.composite import DGRLoss
from ..models.dgrnet import DGRNet
from .engine import (STAGE1_CURRICULUM, STAGE2_CURRICULUM, CurriculumPhase,
                     Engine, EngineConfig,
                     phase_for_step, set_seed, validate, validate_mask)


def _is_uav(cfg) -> bool:
    """True if the config selects the UAV-Rain1k dataset."""
    return cfg.get("dataset_type", "raindrop_clarity") == "uav_rain1k"


def build_dataset(cfg, patch: int, train: bool = True):
    if cfg.get("use_fixtures", False):
        return FixtureDataset(n=cfg.get("fixture_n", 32), size=patch)

    if _is_uav(cfg):
        return UAVRain1k(root=cfg["data_root"], patch_size=patch, train=train,
                         cache_path=cfg.get("mask_scale_cache"),
                         limit=cfg.get("limit"),
                         seed=cfg.get("seed", 42),
                         split="train",
                         val_frac=cfg.get("val_frac", 0.10),
                         mask_floor=cfg.get("mask_floor"))

    # split='train' holds out the val scenes unless an explicit val_roots was
    # given -- otherwise the held-out set is also being trained on and every
    # gate reads high for the wrong reason.
    return RaindropClarity(roots=cfg["roots"], patch_size=patch, train=train,
                           cache_path=cfg.get("mask_scale_cache"),
                           limit=cfg.get("limit"),       # `limit` = CPU dry-runs
                           seed=cfg.get("seed", 42),
                           split="all" if cfg.get("val_roots") else "train",
                           val_frac=cfg.get("val_frac", 0.05),
                           mask_floor=cfg.get("mask_floor"))


def build_val_loader(cfg, workers: int = 0):
    """Validation loader, or None if there is nothing to validate on.

    batch_size is pinned to 1 -- see engine.validate.  Full frames, no crop, no
    augmentation (`train=False`).
    """
    # A `limit` in the config means "this is a dry run".  Validation must honour
    # it or the dry run silently turns into a full pass over the val set at FULL
    # frame size -- minutes to hours on CPU, and the exact thing that makes a
    # 3-step smoke test look like a hang.  Explicit val_limit still wins.
    limit = cfg.get("val_limit") or cfg.get("limit")
    if cfg.get("use_fixtures", False):
        # Smoke path only: fixtures have no held-out split, so this exercises the
        # code, not the model.  Never read a gate off it.
        ds = FixtureDataset(n=cfg.get("fixture_n", 32), size=cfg.get("val_patch", 128))
    elif _is_uav(cfg):
        ds = UAVRain1k(root=cfg["data_root"], train=False,
                       cache_path=cfg.get("mask_scale_cache"), limit=limit,
                       seed=cfg.get("seed", 42),
                       split=cfg.get("val_split", "val"),
                       val_frac=cfg.get("val_frac", 0.10),
                       mask_floor=cfg.get("mask_floor"))
    elif cfg.get("val_roots"):
        ds = RaindropClarity(roots=cfg["val_roots"], train=False,
                             cache_path=cfg.get("mask_scale_cache"), limit=limit,
                             mask_floor=cfg.get("mask_floor"))
    else:
        ds = RaindropClarity(roots=cfg["roots"], train=False,
                             cache_path=cfg.get("mask_scale_cache"), limit=limit,
                             seed=cfg.get("seed", 42),
                             split="val", val_frac=cfg.get("val_frac", 0.05),
                             mask_floor=cfg.get("mask_floor"))
    if len(ds) == 0:
        print("[val] no validation samples -- validation disabled")
        return None
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers,
                      collate_fn=collate, pin_memory=False)


def build_lpips(cfg, device):
    """Construct and SMOKE-TEST the LPIPS metric up front.

    The weights download on first call.  Discovering a missing package or a dead
    network 5 k steps into a four-day run -- and taking the run down with it --
    is the failure this forecloses.  If it cannot be built we say so loudly once
    and report the score with lpips=0, which is wrong-but-known rather than
    silently absent.
    """
    if not cfg.get("val_lpips", True):
        return None
    m = LPIPSMetric(device)
    try:
        z = torch.zeros(1, 3, 64, 64, device=device)
        m(z, z)
        return m
    except Exception as e:                                # noqa: BLE001
        print(f"[val] LPIPS unavailable ({type(e).__name__}: {e})\n"
              f"[val] scores will be reported with lpips=0 and are NOT "
              f"comparable to the leaderboard.  Gate 2 needs this -- fix it "
              f"before Stage 2.")
        return None


def loader_for(ds, micro_batch: int, workers: int = 0):
    # A wrong dataset path is THE most likely operator error, and without this
    # it surfaces as a bare `StopIteration` from inside the training loop --
    # uninterpretable to a non-technical operator, and it looks like a code bug
    # rather than a config mistake.  `drop_last=True` also silently empties the
    # loader when 0 < len(ds) < micro_batch, which reads identically.
    if len(ds) == 0:
        raise RuntimeError(
            "The dataset is EMPTY -- 0 training samples were found.\n"
            "  * Check `roots:` in your config points at a folder that exists.\n"
            "  * That folder must directly contain Drop/, Blur/ and Clear/.\n"
            "  * Filenames must match across all three.\n"
            "See TRAINING_GUIDE.md section 6.")
    if len(ds) < micro_batch:
        raise RuntimeError(
            f"Only {len(ds)} samples but micro_batch={micro_batch}; with "
            f"drop_last=True that yields ZERO batches. Lower micro_batch or "
            f"check the dataset path. See TRAINING_GUIDE.md section 6.")
    return DataLoader(ds, batch_size=micro_batch, shuffle=True, num_workers=workers,
                      collate_fn=collate, drop_last=True, pin_memory=False)


# --------------------------------------------------------------------------
def train_stage0(cfg, device="cuda"):
    """Grounding warm-up: train Phi_M alone on L_mask.

    Without this the SFT conditioning is worse than useless -- it would inject
    noise into every encoder level during the backbone's most fragile phase.

    `grounding_only` short-circuits the forward pass at Phi_M.  The backbone is
    frozen here and the mask does not depend on it, so the 22 HTBs and 14
    NAFBlocks that the earlier version ran on every one of the 10 k steps were
    pure wall-clock: the backward was already confined to Phi_M, the forward was
    not.  The checkpoint is still a full DGRNet state dict, so Stage 1 loads it
    unchanged.
    """
    set_seed(cfg.get("seed", 42))
    model = DGRNet(**cfg.get("model", {})).to(device)
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith("grounding"))
    model.grounding_only = True

    crit = DGRLoss(w_char=0.0, w_log=0.0, w_ssim=0.0, w_fft=0.0, w_aux=0.0, w_mask=1.0)
    eng = Engine(model, crit, EngineConfig(lr=2e-4, total_steps=cfg.get("steps", 10_000),
                                           use_checkpoint=False, **_amp_kw(cfg)), device)
    out_dir = cfg.get("out", ".")
    latest = os.path.join(out_dir, "stage0_latest.pth")
    if cfg.get("resume", True) and os.path.exists(latest):
        eng.load_state_dict(torch.load(latest, map_location=device, weights_only=False))
        print(f"[stage0] RESUMED from {latest} at step {eng.step:,}")

    dl = loader_for(build_dataset(cfg, 128), cfg.get("micro_batch", 16),
                    cfg.get("workers", 0))
    val_dl = build_val_loader(cfg, cfg.get("workers", 0))     # Gate 0 reads this
    steps = cfg.get("steps", 10_000)
    it = iter(dl)

    def finish():
        """Evaluate Gate 0, then save -- in that order.

        Spec §3 gates Stage 0 on mask IoU >= 0.55.  Until now nothing measured
        it, so `stage0.pth` was written unconditionally and Stage 1 conditioned
        every encoder level on a mask that might be worthless -- a failure that
        would only surface as a disappointing Gate 1 days later.

        On failure the weights are still written, to `stage0_FAILED_GATE.pth`.
        Deleting hours of laptop compute to enforce a gate would be its own bug;
        what matters is that the file Stage 1 looks for is not created, so the
        pipeline stops instead of silently continuing on a bad mask.
        """
        model.grounding_only = False      # the saved model is a full DGRNet
        thr = float(cfg.get("gate0_threshold", 0.55))
        strict = bool(cfg.get("gate0_strict", True))
        dst = os.path.join(out_dir, "stage0.pth")

        if val_dl is None:
            print("[stage0] no validation split -- Gate 0 NOT EVALUATED")
            torch.save(eng.state_dict(), dst)
            return

        m = validate_mask(eng.ema.shadow, val_dl, device,
                          threshold=float(cfg.get("gate0_mask_threshold", 0.5)),
                          max_batches=cfg.get("val_max_batches"))
        passed = m["iou"] >= thr
        bar = "PASS" if passed else "FAIL"
        print(f"\n{'=' * 66}\n[stage0] GATE 0 -- mask IoU (EMA weights, threshold 0.5)\n"
              f"  aggregate IoU : {m['iou']:.4f}   (gate: >= {thr})\n"
              f"  per-image mean: {m['iou_per_image']:.4f}   worst frame: {m['iou_min']:.4f}\n"
              f"  frames        : {m['n']}  ({m['empty']} with no drops in either)\n"
              f"  RESULT        : {bar}\n{'=' * 66}")

        if passed or not strict:
            torch.save(eng.state_dict(), dst)
            if not passed:
                print(f"[stage0] gate0_strict is false -- saved anyway to {dst}")
            return
        fail_dst = os.path.join(out_dir, "stage0_FAILED_GATE.pth")
        torch.save(eng.state_dict(), fail_dst)
        raise RuntimeError(
            f"Gate 0 FAILED: mask IoU {m['iou']:.4f} < {thr}.\n"
            f"  Weights were NOT lost -- they are in {fail_dst}.\n"
            f"  `stage0.pth` was deliberately not written, so Stage 1 will not\n"
            f"  run on a mask branch that has not learned anything.\n"
            f"  Most likely causes, in order:\n"
            f"    1. too few Stage-0 steps -- raise `steps` in the config\n"
            f"    2. MASK_FLOOR wrong for this data -- run\n"
            f"       python -m dgrnet.tools.measure_mask_floor --data <dataset dir>\n"
            f"    3. Blur/ is a copy of Clear/ -- then the mask target is the whole\n"
            f"       frame and Phi_M cannot learn it. See TRAINING_GUIDE.md section 6.\n"
            f"  To override knowingly, set `gate0_strict: false` in the config.")

    try:
        while eng.step < steps:
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dl); batch = next(it)
            terms, stepped = eng.train_micro_batch(batch, accum=1)
            if stepped and eng.step % 100 == 0:
                print(f"[stage0] {eng.step}/{steps} mask={terms.get('mask', 0):.4f}")
            if stepped and eng.step % cfg.get("ckpt_every", 5000) == 0:
                torch.save(eng.state_dict(), latest)
    except KeyboardInterrupt:
        torch.save(eng.state_dict(), latest)
        print(f"\n[stage0] interrupted at step {eng.step:,} -- saved to "
              f"stage0_latest.pth. Re-run the SAME command to continue.")
        return eng
    finish()
    return eng


# --------------------------------------------------------------------------
def _train_curriculum(cfg, curriculum, device, tag, ckpt_in=None, engine_cfg=None):
    set_seed(cfg.get("seed", 42))
    model = DGRNet(**cfg.get("model", {}))
    crit = DGRLoss(**cfg.get("loss", {}))
    ecfg = engine_cfg or EngineConfig(total_steps=curriculum[-1].until_step)
    eng = Engine(model, crit, ecfg, device)

    # A resumable checkpoint from THIS stage always wins over the warm start from
    # the previous one -- otherwise resuming would silently rewind to Stage 0.
    _latest = os.path.join(cfg.get("out", "."), f"{tag}_latest.pth")
    _will_resume = cfg.get("resume", True) and os.path.exists(_latest)

    # `init_from` is the CROSS-DATASET fine-tune entry: point it at a finished
    # checkpoint from another dataset (e.g. the UAV-Rain1k run) to start this
    # stage from those weights.  It takes precedence over `ckpt_in`, which is
    # the within-dataset Stage-0 -> Stage-1 handoff.
    #
    # Without this the only way to fine-tune UAV -> Clarity was to point
    # `stage0_ckpt` at a Stage-1 checkpoint, which reads as a bug to anyone
    # else and silently breaks the moment Stage 0 is re-run.
    #
    # Both paths load WEIGHTS ONLY -- optimizer, EMA count, step and LR schedule
    # all restart.  That is deliberate: a fine-tune is a new run with its own
    # schedule, not a continuation, and carrying the old optimizer state over
    # would apply Adam moments from a different data distribution.
    ckpt_in = cfg.get("init_from") or ckpt_in
    if ckpt_in and os.path.exists(ckpt_in) and not _will_resume:
        sd = torch.load(ckpt_in, map_location=device, weights_only=False)
        model.load_state_dict(sd["ema"]["shadow"] if cfg.get("init_from_ema", True)
                              else sd["model"])
        # Re-seed the EMA shadow from the loaded weights.  Engine.__init__ built
        # it by deepcopy BEFORE this load, so without this it still holds the
        # RANDOM init: the warm start is present in the live model and absent
        # from the shadow.  EMA's warm-up decay pulls it back within a few
        # hundred steps, so it never looked broken -- but every checkpoint and
        # every validation in that window reads a model that was never trained
        # from stage0.pth at all.  validate() runs on the shadow (both gates are
        # specified on EMA weights), which is what makes this load-bearing.
        eng.ema.shadow.load_state_dict(model.state_dict())
        print(f"[{tag}] initialised from {ckpt_in} (model + EMA shadow)")
    # Phi_M's 10x lower LR (spec §3 Stage 0) is a property of the OPTIMIZER, set
    # up in Engine._param_groups from cfg.grounding_lr_scale and re-applied by
    # _set_lr on every step.  The previous version assigned g["lr"] once here and
    # let the scheduler overwrite it on the next step -- and the line after it,
    # `eng.opt.add_param_group`, was an attribute reference, not a call, so it
    # did nothing at all.
    for g in eng.opt.param_groups:
        print(f"[{tag}] param group '{g.get('name', '?')}': "
              f"{sum(p.numel() for p in g['params']):,} params, "
              f"lr x{g.get('lr_scale', 1.0)}")

    out_dir = cfg.get("out", ".")
    val_dl = build_val_loader(cfg, cfg.get("workers", 0))
    val_every = int(cfg.get("val_every", 5000))
    lpips_metric = build_lpips(cfg, device) if val_dl is not None else None
    best = {"score": float("-inf"), "step": -1}

    # ---- RESUME ------------------------------------------------------------
    # `{tag}_latest.pth` was being WRITTEN every ckpt_every steps and never read.
    # Any interruption -- closed lid, power loss, OOM, Ctrl-C -- threw away the
    # whole run.  That is survivable on a rented A100 for a day; it is not
    # survivable on a laptop over a week, which is the machine this now has to
    # run on.  Resuming restores model, optimizer, EMA, AMP scaler AND the step
    # counter, so the curriculum phase and LR schedule pick up exactly where they
    # stopped rather than restarting the cosine from the top.
    if _will_resume:
        sd = torch.load(_latest, map_location=device, weights_only=False)
        eng.load_state_dict(sd)
        best.update(sd.get("best", best))
        print(f"[{tag}] RESUMED from {_latest} at step {eng.step:,}"
              f"  (best score so far {best['score']:.4f} at step {best['step']})")
    elif os.path.exists(_latest):
        print(f"[{tag}] resume: false -- {tag}_latest.pth WILL BE OVERWRITTEN")

    def run_val():
        # eng.ema.shadow, NOT eng.model: both gates are specified on EMA weights.
        m = validate(eng.ema.shadow, val_dl, device, lpips_metric,
                     cfg.get("val_max_batches"))
        print(f"[{tag}] VAL step {eng.step}  psnr={m['psnr']:.4f}  "
              f"ssim={m['ssim']:.4f}  lpips={m['lpips']:.4f}  "
              f"score={m['score']:.4f}  (n={m['n']})")
        if m["score"] > best["score"]:
            best.update(m, step=eng.step)
            torch.save(eng.state_dict(), os.path.join(out_dir, f"{tag}_best.pth"))
            print(f"[{tag}] new best score {m['score']:.4f} -> {tag}_best.pth")

    def save_latest():
        # `best` rides along in the checkpoint.  Without it, a resume restarts
        # best.score at -inf and the first validation -- however bad -- overwrites
        # {tag}_best.pth, destroying the best model of the run.
        torch.save({**eng.state_dict(), "best": best},
                   os.path.join(out_dir, f"{tag}_latest.pth"))

    total = curriculum[-1].until_step
    # phase_for_step(eng.step, ...) not (0, ...): on resume the curriculum must
    # start at the phase the run was actually in, not back at the first one.
    ph = phase_for_step(eng.step, curriculum)
    dl = loader_for(build_dataset(cfg, ph.patch), ph.micro_batch, cfg.get("workers", 0))
    it = iter(dl)
    try:
        while eng.step < total:
            new_ph = phase_for_step(eng.step, curriculum)
            if new_ph is not ph:
                ph = new_ph
                print(f"[{tag}] curriculum -> patch {ph.patch}, micro {ph.micro_batch}, "
                      f"accum {ph.accum} (effective {ph.effective_batch})")
                dl = loader_for(build_dataset(cfg, ph.patch), ph.micro_batch, cfg.get("workers", 0))
                it = iter(dl)
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dl); batch = next(it)
            terms, stepped = eng.train_micro_batch(batch, accum=ph.accum)
            if stepped and eng.step % ecfg.log_every == 0:
                msg = "  ".join(f"{k}={v:.4f}" for k, v in terms.items()
                                if k in ("total", "char", "log", "ssim", "fft", "aux", "mask"))
                print(f"[{tag}] {eng.step}/{total} lr={eng.lr_at(eng.step):.2e}  {msg}")
            # ORDER MATTERS: validate BEFORE checkpointing.  The other way
            # round, save_latest() persists a `best` that predates this step's
            # validation, so a resume restores a stale (often -inf) best and the
            # first post-resume validation overwrites {tag}_best.pth with a worse
            # model -- the exact failure `best` was put in the checkpoint to stop.
            if stepped and val_dl is not None and eng.step % val_every == 0:
                run_val()
            if stepped and eng.step % cfg.get("ckpt_every", 5000) == 0:
                save_latest()
    except KeyboardInterrupt:
        # Ctrl-C is a NORMAL way to stop a laptop run, not a crash.  Without this
        # the operator loses everything back to the last ckpt_every boundary.
        save_latest()
        print(f"\n[{tag}] interrupted at step {eng.step:,} -- saved to "
              f"{tag}_latest.pth. Re-run the SAME command to continue.")
        return eng
    torch.save(eng.state_dict(), os.path.join(out_dir, f"{tag}_final.pth"))
    if val_dl is not None:
        run_val()                                   # always score the final state
        save_latest()          # so `best` from that last validation is durable
        print(f"[{tag}] BEST score {best['score']:.4f} at step {best['step']}  "
              f"(psnr={best['psnr']:.4f} ssim={best['ssim']:.4f} "
              f"lpips={best['lpips']:.4f}) -> {tag}_best.pth")
    return eng


def _ckpt_flag(cfg, default: bool = True) -> bool:
    """`use_checkpoint` comes from the YAML model block, not from a hard-coded
    engine default that silently overrode it."""
    return bool(cfg.get("model", {}).get("use_checkpoint", default))


def curriculum_from(cfg, key: str, default):
    """Curriculum from the YAML, or the production default.

    A laptop cannot run the 200 k-step / 256 px production curriculum, and the
    operator must not have to edit engine.py to change it -- editing source is
    how a config change becomes a silent bug.  YAML form::

        stage1_curriculum:
          - {until_step: 30000, patch: 128, micro_batch: 4, accum: 4}
    """
    spec = cfg.get(key)
    if not spec:
        return default
    cur = [CurriculumPhase(**p) for p in spec]
    assert all(b.until_step > a.until_step for a, b in zip(cur, cur[1:])), (
        f"{key}: until_step must increase; got "
        f"{[p.until_step for p in cur]}")
    return cur


def _amp_kw(cfg) -> dict:
    """AMP settings from the YAML.

    `amp_dtype` matters on a laptop: bf16 needs Ampere (RTX 30-series) or newer.
    On a GTX 16-series or RTX 20-series it is emulated and SLOWER than fp32, so
    those cards want fp16.  The engine's GradScaler switches itself on for fp16
    and off for bf16 automatically.
    """
    kw = {}
    if "amp" in cfg:
        kw["amp"] = bool(cfg["amp"])
    if "amp_dtype" in cfg:
        assert cfg["amp_dtype"] in ("bf16", "fp16"), cfg["amp_dtype"]
        kw["amp_dtype"] = cfg["amp_dtype"]
    return kw


def train_stage1(cfg, device="cuda"):
    cur = curriculum_from(cfg, "stage1_curriculum", STAGE1_CURRICULUM)
    return _train_curriculum(
        cfg, cur, device, "stage1",
        ckpt_in=cfg.get("stage0_ckpt"),
        # grounding_lr_scale=0.1: Phi_M enters joint training at LR/10 so the
        # warm-started mask is refined, not overwritten (spec §3 Stage 0).
        engine_cfg=EngineConfig(lr=cfg.get("lr", 3e-4),
                                total_steps=cur[-1].until_step,
                                use_checkpoint=_ckpt_flag(cfg),
                                log_every=cfg.get("log_every", 100),
                                grounding_lr_scale=0.1, **_amp_kw(cfg)))


def train_stage2(cfg, device="cuda"):
    cur = curriculum_from(cfg, "stage2_curriculum", STAGE2_CURRICULUM)
    return _train_curriculum(
        cfg, cur, device, "stage2",
        ckpt_in=cfg.get("stage1_ckpt"),
        # Stage 2 is fully joint: by now Phi_M has trained alongside the backbone
        # for 200 k steps and has no privileged status left to protect.
        engine_cfg=EngineConfig(lr=cfg.get("lr2", 1e-4), total_steps=cur[-1].until_step,
                                restart_period=cfg.get("restart_period", 25_000),
                                log_every=cfg.get("log_every", 100),
                                use_checkpoint=_ckpt_flag(cfg), **_amp_kw(cfg)))


# --------------------------------------------------------------------------
if __name__ == "__main__":
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["0", "1", "2"], required=True)
    ap.add_argument("--config", default="dgrnet/configs/dgrnet_base.yaml")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)
    os.makedirs(cfg.get("out", "."), exist_ok=True)
    {"0": train_stage0, "1": train_stage1, "2": train_stage2}[a.stage](cfg, a.device)
