#!/bin/bash
# 分解单步耗时：数据准备 / 前向 / 反向，各占多少
set -u
cd /root/exp/code
CUDA_VISIBLE_DEVICES=0 python3 - <<'EOF'
import sys, time, torch, numpy as np
sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build
from train_gpt2 import Shards, step_windows, SEQ_PER_STEP, T

torch.backends.cuda.matmul.allow_tf32 = True
m = build(r=4, row_gamma=0.3).to("cuda")
opt = torch.optim.AdamW(m.parameters(), lr=1e-5)

files = [f"/root/data/fineweb10B/fineweb_train_{i:06d}.bin" for i in range(1, 11)]
sh = Shards(files)
win = step_windows(1337, 20000, sh)

MICRO = 2
NITER = 32            # 一个 step 里每卡 128 次迭代，这里取 32 次做样本
torch.cuda.synchronize()

t_data = t_fwd = t_bwd = 0.0
for it in range(NITER):
    sl = win[it * MICRO:(it + 1) * MICRO]
    t0 = time.perf_counter()
    x, y = sh.batch(sl)
    x = x.to("cuda", non_blocking=True); y = y.to("cuda", non_blocking=True)
    t1 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = m.loss(x, y, chunk=128)
    t2 = time.perf_counter()
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    t3 = time.perf_counter()
    t_data += t1 - t0; t_fwd += t2 - t1; t_bwd += t3 - t2
    torch.cuda.synchronize()

tot = t_data + t_fwd + t_bwd
print(f"  {NITER} 次微批（micro={MICRO}）的耗时分解：")
print(f"    数据准备 {t_data/NITER*1000:7.2f} ms  ({t_data/tot*100:5.1f}%)")
print(f"    前向     {t_fwd/NITER*1000:7.2f} ms  ({t_fwd/tot*100:5.1f}%)")
print(f"    反向+更新 {t_bwd/NITER*1000:7.2f} ms  ({t_bwd/tot*100:5.1f}%)")
print(f"    合计     {tot/NITER*1000:7.2f} ms/微批")
n_step = 128
print(f"  外推一个 step（{n_step} 次微批/卡）：{tot/NITER*n_step:6.2f} s")
print(f"  实测 step 约 25.3 s → 差 {tot/NITER*n_step - 25.3:+.2f} s（差额=梯度同步/评估/存盘）")
EOF
