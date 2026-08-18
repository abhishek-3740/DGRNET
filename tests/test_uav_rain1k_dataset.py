"""
UAV-Rain1k dataset wiring tests.

Verifies:
  1. Hash-based 90/10 train/val split determinism and coverage.
  2. Batch shapes from a real (or mocked) UAV-Rain1k dataset.
  3. Forward + loss pass through DGRNet on UAV-Rain1k batch format.
  4. RaindropClarity path is unaffected (no regressions).
  5. build_dataset and build_val_loader dispatch correctly.
"""
from __future__ import annotations

import os
import sys
import tempfile

import torch
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# 1. Hash-based split determinism and coverage
# ---------------------------------------------------------------------------

def test_split_determinism():
    """The hash-based split must be deterministic and produce ~10% val."""
    from dgrnet.data.uav_rain1k import _in_val_split

    basenames = [f"{i}.png" for i in range(1, 801)]
    val_42 = [b for b in basenames if _in_val_split(b, 0.10, 42)]
    val_42b = [b for b in basenames if _in_val_split(b, 0.10, 42)]
    val_99 = [b for b in basenames if _in_val_split(b, 0.10, 99)]

    # Same seed -> same split
    assert val_42 == val_42b, "split is not deterministic"

    # Different seed -> different split (with high probability)
    assert val_42 != val_99, "different seeds should (almost surely) give different splits"

    # Roughly 10%: expect 60-120 out of 800 (3 sigma around 80)
    n = len(val_42)
    assert 40 < n < 140, f"expected ~80 val samples, got {n}"

    # No overlap: train + val = all
    train_42 = [b for b in basenames if not _in_val_split(b, 0.10, 42)]
    assert len(train_42) + len(val_42) == 800, "train + val must cover all 800"
    assert set(train_42).isdisjoint(set(val_42)), "train and val must not overlap"

    print("  [1/5] split determinism and coverage: OK "
          f"({len(train_42)} train, {len(val_42)} val)")


# ---------------------------------------------------------------------------
# 2. Dataset construction with synthetic on-disk images
# ---------------------------------------------------------------------------

def _make_fake_uav(root: str, n_train: int = 20, n_test: int = 5, size: int = 64):
    """Create a minimal UAV-Rain1k layout on disk with random images."""
    for sub, count in [("train", n_train), ("test", n_test)]:
        for kind in ("input", "target"):
            d = os.path.join(root, sub, kind)
            os.makedirs(d, exist_ok=True)
            for i in range(1, count + 1):
                img = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)
                Image.fromarray(img).save(os.path.join(d, f"{i}.png"))


def test_dataset_shapes():
    """UAVRain1k returns correct dict keys and tensor shapes."""
    from dgrnet.data.uav_rain1k import UAVRain1k

    with tempfile.TemporaryDirectory() as tmp:
        _make_fake_uav(tmp, n_train=20, n_test=5, size=64)

        # Train split
        ds_train = UAVRain1k(root=tmp, patch_size=32, train=True,
                             split="train", val_frac=0.10, seed=42)
        ds_val = UAVRain1k(root=tmp, patch_size=32, train=False,
                           split="val", val_frac=0.10, seed=42)

        # train + val must cover all 20 training images
        assert len(ds_train) + len(ds_val) == 20, (
            f"train ({len(ds_train)}) + val ({len(ds_val)}) != 20")

        # Check a sample
        if len(ds_train) > 0:
            item = ds_train[0]
            assert set(item.keys()) >= {"x_tilde", "x0", "b0", "mask",
                                        "category", "scene_id", "is_triplet"}
            assert item["x_tilde"].shape == (3, 32, 32), item["x_tilde"].shape
            assert item["x0"].shape == (3, 32, 32), item["x0"].shape
            assert item["b0"].shape == (3, 32, 32), item["b0"].shape
            assert item["mask"].shape == (1, 32, 32), item["mask"].shape
            assert item["is_triplet"] is False
            assert item["category"] == "uav_rain"
            assert item["scene_id"].startswith("uav/")

        # Val: no augmentation, full-frame
        if len(ds_val) > 0:
            item_v = ds_val[0]
            assert item_v["x_tilde"].shape[0] == 3  # channels
            assert item_v["x_tilde"].shape == item_v["b0"].shape

        # Test split
        ds_test = UAVRain1k(root=tmp, patch_size=64, train=False,
                            split="test", seed=42)
        assert len(ds_test) == 5, f"test set should have 5 samples, got {len(ds_test)}"

        print(f"  [2/5] dataset shapes: OK "
              f"(train={len(ds_train)}, val={len(ds_val)}, test={len(ds_test)})")


# ---------------------------------------------------------------------------
# 3. Forward + loss pass on UAV-Rain1k batch format
# ---------------------------------------------------------------------------

def test_forward_loss_pass():
    """A UAV-Rain1k batch must flow through DGRNet and DGRLoss without error."""
    from dgrnet.data.uav_rain1k import UAVRain1k
    from dgrnet.data.transforms import collate
    from dgrnet.models.dgrnet import DGRNet
    from dgrnet.losses.composite import DGRLoss

    with tempfile.TemporaryDirectory() as tmp:
        _make_fake_uav(tmp, n_train=8, size=64)
        ds = UAVRain1k(root=tmp, patch_size=32, train=True,
                       split="all", seed=42)
        batch = collate([ds[i] for i in range(min(2, len(ds)))])

        model = DGRNet(width=36, enc_blocks=[4, 4, 6], latent_blocks=8,
                       dec_blocks=[6, 4, 4], heads=[1, 2, 4, 8],
                       ffn_expansion=2.6667, use_checkpoint=False)
        model.eval()

        with torch.no_grad():
            out = model(batch["x_tilde"])

        assert "out" in out and "mask" in out and "aux_x0" in out, (
            f"model output keys: {list(out.keys())}")
        assert out["out"].shape == batch["b0"].shape, (
            f"output shape {out['out'].shape} != target shape {batch['b0'].shape}")

        # Loss
        crit = DGRLoss(w_aux=0.05, w_mask=0.10)  # UAV-Rain1k weights
        total, terms = crit(out, batch, step=0)
        assert torch.isfinite(total), f"loss is not finite: {total}"
        assert "char" in terms and "mask" in terms, f"terms: {list(terms.keys())}"

        print(f"  [3/5] forward + loss pass: OK (total={terms['total']:.4f})")


# ---------------------------------------------------------------------------
# 4. RaindropClarity path unaffected
# ---------------------------------------------------------------------------

def test_raindrop_clarity_unaffected():
    """The RaindropClarity loader must still work after our changes."""
    from dgrnet.data.raindrop_clarity import RaindropClarity, FixtureDataset

    # FixtureDataset is the simplest way to verify the import chain is intact
    ds = FixtureDataset(n=8, size=64)
    assert len(ds) == 8
    item = ds[0]
    assert set(item.keys()) >= {"x_tilde", "x0", "b0", "mask",
                                "category", "scene_id", "is_triplet"}
    assert item["x_tilde"].shape == (3, 64, 64)

    # RaindropClarity with empty roots should give 0 samples (not crash)
    ds_empty = RaindropClarity(roots=[], patch_size=64, train=True)
    assert len(ds_empty) == 0

    print("  [4/5] RaindropClarity path: OK (unaffected)")


# ---------------------------------------------------------------------------
# 5. build_dataset / build_val_loader dispatch
# ---------------------------------------------------------------------------

def test_build_dispatch():
    """build_dataset and build_val_loader dispatch correctly on dataset_type."""
    from dgrnet.train.stage1_pretrain import build_dataset, build_val_loader, _is_uav

    # Default (no dataset_type) should NOT select UAV
    assert not _is_uav({}), "default should be raindrop_clarity"
    assert not _is_uav({"dataset_type": "raindrop_clarity"})
    assert _is_uav({"dataset_type": "uav_rain1k"})

    # Fixture path still works
    cfg_fix = {"use_fixtures": True, "fixture_n": 8}
    ds = build_dataset(cfg_fix, patch=32, train=True)
    assert len(ds) == 8

    with tempfile.TemporaryDirectory() as tmp:
        _make_fake_uav(tmp, n_train=12, size=64)
        cfg_uav = {
            "dataset_type": "uav_rain1k",
            "data_root": tmp,
            "seed": 42,
            "val_frac": 0.10,
        }
        ds_t = build_dataset(cfg_uav, patch=32, train=True)
        assert len(ds_t) > 0, "UAV train dataset is empty"

        vl = build_val_loader(cfg_uav, workers=0)
        assert vl is not None, "UAV val loader is None"
        assert len(vl.dataset) > 0, "UAV val dataset is empty"

        # train + val = 12
        assert len(ds_t) + len(vl.dataset) == 12, (
            f"train ({len(ds_t)}) + val ({len(vl.dataset)}) != 12")

    print("  [5/5] build_dataset dispatch: OK")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_all():
    print("\n=== UAV-Rain1k dataset wiring tests ===\n")
    passed = 0
    for name, fn in [
        ("split_determinism", test_split_determinism),
        ("dataset_shapes", test_dataset_shapes),
        ("forward_loss_pass", test_forward_loss_pass),
        ("raindrop_clarity_unaffected", test_raindrop_clarity_unaffected),
        ("build_dispatch", test_build_dispatch),
    ]:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    total = 5
    print(f"\n  {passed}/{total} tests passed\n")
    return passed == total


if __name__ == "__main__":
    ok = run_all()
    sys.exit(0 if ok else 1)
