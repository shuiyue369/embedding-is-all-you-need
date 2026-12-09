#!/bin/bash
/usr/local/miniconda3/envs/py312/bin/python - <<'EOF'
import numpy as np
a = np.memmap("/root/data/fineweb10B/fineweb_train_000001.bin", dtype=np.uint16, mode="r")
print("first 16:", a[:16].tolist())
bad = np.where(a[:1000] > 50256)[0]
print("positions >50256 in first 1000:", bad.tolist())
b = np.memmap("/root/data/fineweb10B/fineweb_val_000000.bin", dtype=np.uint16, mode="r")
print("val first 16:", b[:16].tolist(), "bad:", np.where(b[:1000] > 50256)[0].tolist())
EOF
