#!/bin/bash
# 等 r=1 跑完后，在 GPU0 上接跑 r=3 —— 同预算、同数据顺序、同 schedule
# 目的：一次实验拿到 r=1 / r=3 / r=4 三个点，直接回答"r=4 是否多余"
set -u
cd /root/exp/code

echo "等待 r=1 结束…"
while pgrep -f "train_gpt2.py --r 1 " > /dev/null; do sleep 60; done
echo "r=1 已结束，启动 r=3  $(date)"

CUDA_VISIBLE_DEVICES=0 setsid nohup python3 -u train_gpt2.py --r 3 \
  --micro 2 --accum 256 \
  --steps 572 --peak-lr 6e-4 --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
  --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
  --out /root/exp/results/r3_full.jsonl \
  --ckpt /root/exp/ckpt/r3_full.pt --resume \
  > /root/exp/logs/r3_full.log 2>&1 < /dev/null &
echo "  r=3 pid $!"
sleep 5
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
