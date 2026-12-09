#!/bin/bash
sed -n '50,100p' /root/exp/code/train_gpt2_r.py
echo "=== token overflow check ==="
/usr/local/miniconda3/envs/py312/bin/python - <<'EOF'
import numpy as np
for name in ("fineweb_train_000001.bin", "fineweb_train_000050.bin", "fineweb_val_000000.bin"):
    a = np.memmap("/root/data/fineweb10B/" + name, dtype=np.uint16, mode="r")
    sub = a[:20_000_000]
    over = int((sub > 50256).sum())
    print(name, "len", len(a), "max", int(sub.max()), "over50256", over, "frac %.2e" % (over / len(sub)))
EOF
