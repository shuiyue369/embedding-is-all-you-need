#!/bin/bash
cd /root/exp
mkdir -p results logs
setsid nohup python3 train/train_spec.py \
  --corpus thuc --r 1 --blocks 5 --tokens 300000000 \
  --vocab 4000 --batch 128 --eval-every 2000 --patience 3 --eval-nb 32 \
  --out /root/exp/results/upper_r1.jsonl \
  > /root/exp/logs/upper_r1.log 2>&1 < /dev/null &
echo "started r=1"
sleep 5
pgrep -fa train_spec.py | head -2
