"""Long-context check: full vs W=1 grouped attention at T=1920."""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
STEPS = int(os.environ.get("STEPS", "2500"))
OUT = os.path.join(HERE, "runs", "longctx")

CONFIGS = [
    ("full",   ["--attn", "full"], [0, 1]),
    ("sum_w1", ["--attn", "gha", "--coarse", "summary", "--local-groups", "1"], [0, 1]),
]

os.makedirs(OUT, exist_ok=True)
for name, extra, seeds in CONFIGS:
    for seed in seeds:
        path = os.path.join(OUT, f"{name}_s{seed}.json")
        if os.path.exists(path):
            print(f"SKIP {name} s{seed}", flush=True)
            continue
        cmd = [PY, os.path.join(HERE, "train.py"), "--name", name, "--seed", str(seed),
               "--steps", str(STEPS), "--seq-len", "1920", "--batch-size", "8",
               "--eval-interval", "250", "--out-dir", OUT] + extra
        print(f"\n=== RUN {name} s{seed} @ {time.strftime('%H:%M:%S')} ===", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=HERE)
        print(f"=== END {name} s{seed} rc={r.returncode} {time.time()-t0:.0f}s ===", flush=True)
print("ALL DONE", flush=True)
