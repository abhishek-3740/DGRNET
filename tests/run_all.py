"""Run the whole Phase-A verification ladder V1-V14 plus the spec §8 checklist.

    python tests/run_all.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable

SUITES = [
    ("V6      losses",                    ["tests/test_v6_losses.py"]),
    ("V5      mask + transforms",         ["tests/test_v5_mask.py"]),
    ("A5/V12/V14  histogram transformer", ["tests/test_v12_htb.py"]),
    ("A6/V3/V13   SFT + gate",            ["tests/test_v3v13_sft_gate.py"]),
    ("V1/V2/V4    full model",            ["tests/test_v1v2v4_model.py"]),
    ("V7/V8/V9    training engine",       ["tests/test_v7v8v9_engine.py"]),
    ("A10/V10     metrics + TTA",         ["tests/test_v10_metrics_tta.py"]),
    ("V11         scene fusion",          ["tests/test_v11_scene.py"]),
    ("V16      norm option + validate",   ["tests/test_v16_norm_val.py"]),
    ("V17      vs Histoformer/NAFNet",    ["tests/test_v17_reference_equivalence.py"]),
    ("V18      resume after interrupt",   ["tests/test_v18_resume.py"]),
    ("V19      UAV-Rain1k wiring",        ["tests/test_uav_rain1k_dataset.py"]),
    ("spec §8     safety checklist",      ["-m", "dgrnet.tools.safety_checks"]),
    # Real-data suites.  Both SKIP cleanly (exit 0) when Dataset/ is absent, so
    # the ladder stays runnable on a machine that has only the code.
    ("real data   micro-verification",    ["tests/micro_train_test.py"]),
    ("Phase B     logic dry-runs",        ["tests/test_phase_b_logic.py"]),
]

env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=ROOT)
results = []
for name, args in SUITES:
    print(f"\n{'=' * 72}\n>>> {name}\n{'=' * 72}")
    r = subprocess.run([PY] + args, cwd=ROOT, env=env)
    results.append((name, r.returncode == 0))

print(f"\n{'=' * 72}\nPHASE A VERIFICATION SUMMARY\n{'=' * 72}")
for name, ok in results:
    print(f"  [{'PASS' if ok else 'FAIL'}]  {name}")
n_ok = sum(1 for _, ok in results if ok)
print(f"\n  {n_ok}/{len(results)} suites passed")
sys.exit(0 if n_ok == len(results) else 1)
