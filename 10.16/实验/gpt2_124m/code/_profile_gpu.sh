#!/bin/bash
# 在 GPU1 上测：同样的数据反复跑，纯 GPU 吞吐（无数据准备开销）
set -u
cd /root/exp/code
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 - <<'EOF'
import sys, time, torch
sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build
from train_gpt2 import Shards, step_windows

m = build(r=4, row_gamma=0.3).to("cuda")
opt = torch.optim.AdamW(m.parameters(), lr=1e-6)

files = [f"/root/data/fineweb10B/fineweb_train_{i:06d}.bin" for i in range(1, 11)]
sh = Shards(files)
win = step_windows(1337, 20000, sh)

for MICRO in (2, 4):
    sl = win[:MICRO]
    x, y = sh.batch(sl)
    x = x.to("cuda"); y = y.to("cuda")
    for _ in range(3):                      # 预热
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l = m.loss(x, y, chunk=64)
        l.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    N = 12
    t0 = time.perf_counter()
    for _ in range(N):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l = m.loss(x, y, chunk=64)
        l.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / N
    tok = MICRO * 1024
    print(f"  micro={MICRO}: 每次微批 {dt*1000:6.1f} ms   {tok/dt/1000:5.2f}k tok/s/卡")
    print(f"           外推 step（128/{512//MICRO} 次）: {dt*(512//MICRO):5.1f} s")
EOF
