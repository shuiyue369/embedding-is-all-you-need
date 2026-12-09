#!/bin/bash
# 只跑 r=2 和 r=3；r=4 等用户看过 r<=3 的结果再决定
cd /root/exp
mkdir -p results logs

while pgrep -f "python3 train/train_spec.py" > /dev/null; do
  sleep 30
done
echo "[chain2] r=1 已结束 $(date '+%H:%M:%S')，开始 r=2"

python3 train/train_spec.py \
  --corpus thuc --r 2 --blocks 5 --tokens 300000000 \
  --vocab 4000 --batch 128 --eval-every 2000 --patience 3 --eval-nb 32 \
  --out /root/exp/results/upper_r2.jsonl \
  > /root/exp/logs/upper_r2.log 2>&1
echo "[chain2] r=2 结束 $(date '+%H:%M:%S')，开始 r=3"

python3 train/train_spec.py \
  --corpus thuc --r 3 --blocks 5 --tokens 300000000 \
  --vocab 4000 --batch 128 --eval-every 2000 --patience 3 --eval-nb 32 \
  --out /root/exp/results/upper_r3.jsonl \
  > /root/exp/logs/upper_r3.log 2>&1
echo "[chain2] r<=3 全部结束 $(date '+%H:%M:%S')"
