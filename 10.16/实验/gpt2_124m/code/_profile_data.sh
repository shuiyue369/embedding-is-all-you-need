#!/bin/bash
# 只测 CPU 端数据准备耗时（不占 GPU）
set -u
cd /root/exp/code
python3 - <<'EOF'
import sys, time
sys.path.insert(0, "/root/exp/code")
from train_gpt2 import Shards, step_windows, SEQ_PER_STEP, T

files = [f"/root/data/fineweb10B/fineweb_train_{i:06d}.bin" for i in range(1, 11)]
sh = Shards(files)
win = step_windows(1337, 20000, sh)
print(f"  一个 step 的窗口数 {len(win)}，T={T}")

for MICRO in (2, 4, 8):
    N = 512 // MICRO           # 覆盖全部 512 条序列
    t0 = time.perf_counter()
    for it in range(N):
        sl = win[it * MICRO:(it + 1) * MICRO]
        x, y = sh.batch(sl)
    t1 = time.perf_counter()
    tot = t1 - t0
    print(f"  micro={MICRO}: {N:3d} 次微批的数据准备共 {tot*1000:7.1f} ms "
          f"（每微批 {tot/N*1000:5.2f} ms）→ 占 25.3s/step 的 {tot/25.3*100:4.1f}%")
EOF
