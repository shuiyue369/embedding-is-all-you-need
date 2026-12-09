#!/bin/bash
# 等 r=3 真正跑完（以 jsonl 里的 final 记录为准，避免用进程名判断产生竞态）后接跑 r=2
set -u
cd /root/exp/code
REF=/root/exp/results/r3_full.jsonl

echo "等待 r=3 完成…  $(date)"
while ! grep -q '"final": true' "$REF" 2>/dev/null; do sleep 60; done
echo "r=3 完成，启动 r=2  $(date)"

CUDA_VISIBLE_DEVICES=0 setsid nohup python3 -u train_gpt2.py --r 2 \
  --micro 4 --accum 128 \
  --steps 572 --peak-lr 6e-4 --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
  --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
  --out /root/exp/results/r2_full.jsonl \
  --ckpt /root/exp/ckpt/r2_full.pt --resume \
  > /root/exp/logs/r2_full.log 2>&1 < /dev/null &
echo "  r=2 pid $!"
sleep 5
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
