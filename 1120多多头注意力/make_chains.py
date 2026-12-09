# -*- coding: utf-8 -*-
"""多头数实验：对照 r=2 下 n_head=12 / 16 / 24 的训练脚本生成器。

不直接跑，只负责生成 chain 脚本，供手动确认后启动。
"""
import os

CODE = r"C:\Users\34318\Desktop\embedding is all you need\10.16\实验\gpt2_124m\code"
OUT = os.path.dirname(os.path.abspath(__file__))

TEMPLATE = """#!/bin/bash
# 多头实验：r=2, n_head={H} (hd={HD})  第一轮 10B
set -u
cd /root/exp/code_v3
export OMP_NUM_THREADS=1
export NCCL_DEBUG=WARN

CKPT=/root/exp/ckpt/h{H}_10B.pt
OUT=/root/exp/results/h{H}_10B.jsonl
LOG=/root/exp/logs/h{H}_10B.log

CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \\
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=299{port} \\
  -- train_gpt2.py --r 2 --micro 4 --accum 128 --ddp --n-head {H} \\
  --mlp-row-bias 1 --row-std 0.08 --data-order seq --readout mean \\
  --steps {steps} --peak-lr 6e-4 --warmup 700 --wd 0.1 --clip 1.0 \\
  --seed 1337 --eval-every 200 --save-every 200 \\
  --out "$OUT" --ckpt "$CKPT" >> "$LOG" 2>&1
echo "h{H} rc=$? $(date)" >> /root/exp/logs/h{H}_cycles.log
"""

# 19080 步 × 524,288 token ≈ 10.0B
for H, port in ((12, 11), (16, 16), (24, 24)):
    hd = 768 // H
    p = os.path.join(OUT, f"chain_h{H}_10B.sh")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(TEMPLATE.format(H=H, HD=hd, port=port, steps=19080))
    print(f"  已生成 {os.path.basename(p)}  (hd={hd})")
