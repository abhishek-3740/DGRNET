import os
import sys
import subprocess
import re

def run(cmd, capture=False):
    print(f"\n[RUN] {cmd}")
    sys.stdout.flush()
    if capture:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True)
    else:
        return subprocess.run(cmd, shell=True)

venv_py = r"dgrnet_env\Scripts\python.exe"

print("--- STEP 4.1: TRAIN STAGE 0 ---")
run(f"{venv_py} -m dgrnet.train.stage1_pretrain --stage 0 --config dgrnet/configs/dgrnet_uav_rain1k.yaml")

print("--- STEP 4.2: GATE 0 SWEEP ---")
r = run(f"{venv_py} -m dgrnet.tools.eval_gate0 --config dgrnet/configs/dgrnet_uav_rain1k.yaml --sweep", capture=True)
print(r.stdout)
with open("gate0_sweep.txt", "w") as f:
    f.write(r.stdout)

print("--- STEP 4.3: TRAIN STAGE 1 (with auto-stopping) ---")
cmd = f"{venv_py} -m dgrnet.train.stage1_pretrain --stage 1 --config dgrnet/configs/dgrnet_uav_rain1k.yaml"
print(f"[RUN] {cmd}")
sys.stdout.flush()

psnr_history = []
declines = 0
best_psnr = 0.0

with open("training_log.txt", "w") as log_f:
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="")
        log_f.write(line)
        log_f.flush()
        
        # Check for NaNs
        if "nan" in line.lower() or "inf" in line.lower():
            if "loss" in line.lower():
                print(">>> DETECTED NaN/Inf IN LOSS. STOPPING.")
                p.terminate()
                sys.exit(1)
                
        # Parse validation PSNR
        match = re.search(r"psnr=([\d\.]+)", line.lower())
        if match:
            psnr = float(match.group(1))
            if psnr > best_psnr:
                best_psnr = psnr
                declines = 0
            else:
                declines += 1
                
            if declines >= 5:
                print(f">>> PSNR declined/plateaued 5 times (best={best_psnr:.2f}, current={psnr:.2f}). OVERFITTING DETECTED. Stopping training.")
                p.terminate()
                break
    p.wait()

print("--- STEP 5: EVALUATE ---")
r1 = run(f"{venv_py} -m dgrnet.tools.evaluate --config dgrnet/configs/dgrnet_uav_rain1k.yaml --weights runs/uav_rain1k/stage1_best.pth --split test", capture=True)
print("NO TTA:")
print(r1.stdout)
with open("eval_no_tta.txt", "w") as f:
    f.write(r1.stdout)

r2 = run(f"{venv_py} -m dgrnet.tools.evaluate --config dgrnet/configs/dgrnet_uav_rain1k.yaml --weights runs/uav_rain1k/stage1_best.pth --split test --tta", capture=True)
print("WITH TTA:")
print(r2.stdout)
with open("eval_tta.txt", "w") as f:
    f.write(r2.stdout)

print("ALL DONE.")
