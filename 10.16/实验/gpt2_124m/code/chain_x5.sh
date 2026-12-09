#!/bin/bash
# 诊断性消融：把 row_emb 初始化放大 5×（0.10），检验"行一开始就分得开"能否避免行坍缩。
# 这是**独立的诊断 run**，不替换主对照（r=1/2/3/4 全部保持原样）。
# 触发条件：r=4 主 run 写出 final 记录后，在 GPU1 上启动。
set -u
cd /root/exp/code
REF=/root/exp/results/r4_full.jsonl

echo "等待 r=4 完成…  $(date)"
while ! grep -q '"final": true' "$REF" 2>/dev/null; do sleep 60; done
echo "r=4 完成，启动 r4x5（row_std=0.10）  $(date)"

CUDA_VISIBLE_DEVICES=1 setsid nohup python3 -u train_gpt2.py --r 4 \
  --micro 2 --accum 256 \
  --steps 572 --peak-lr 6e-4 --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
  --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
  --row-std 0.10 \
  --out /root/exp/results/r4x5_full.jsonl \
  --ckpt /root/exp/ckpt/r4x5_full.pt --resume \
  > /root/exp/logs/r4x5_full.log 2>&1 < /dev/null &
echo "  r4x5 pid $!"
sleep 5
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
