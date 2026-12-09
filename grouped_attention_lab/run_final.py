"""Run the final multi-seed experiment sweep sequentially."""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
STEPS = int(os.environ.get("STEPS", "4000"))
OUT = os.path.join(HERE, "runs", "final")

CONFIGS = [
    ("full",    ["--attn", "full"], [0, 1, 2]),
    ("sum_w2",  ["--attn", "gha", "--coarse", "summary", "--local-groups", "2"], [0, 1, 2]),
    ("tok_w2",  ["--attn", "gha", "--coarse", "token", "--local-groups", "2"], [0, 1, 2]),
    ("sum_w0",  ["--attn", "gha", "--coarse", "summary", "--local-groups", "0"], [0, 1, 2]),
    ("sum_w1",  ["--attn", "gha", "--coarse", "summary", "--local-groups", "1"], [0, 1, 2]),
    ("tok_w3",  ["--attn", "gha", "--coarse", "token", "--local-groups", "3"], [0, 1]),
    ("alt_w2",  ["--attn", "gha", "--layer-mode", "alternate", "--coarse", "summary", "--local-groups", "2"], [0, 1]),
]

os.makedirs(OUT, exist_ok=True)
for name, extra, seeds in CONFIGS:
    for seed in seeds:
        path = os.path.join(OUT, f"{name}_s{seed}.json")
        if os.path.exists(path):
            print(f"SKIP {name} s{seed} (exists)", flush=True)
            continue
        cmd = [PY, os.path.join(HERE, "train.py"), "--name", name, "--seed", str(seed),
               "--steps", str(STEPS), "--seq-len", "640", "--batch-size", "16",
               "--eval-interval", "250", "--out-dir", OUT] + extra
        print(f"\n=== RUN {name} s{seed} @ {time.strftime('%H:%M:%S')} ===", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=HERE)
        print(f"=== END {name} s{seed} rc={r.returncode} {time.time()-t0:.0f}s ===", flush=True)
        if r.returncode != 0:
            print("WARNING: run failed, continuing", flush=True)
print("ALL DONE", flush=True)
