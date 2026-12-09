#!/bin/bash
cd /root/exp
mkdir -p results logs

wait_for_r1() {
  while pgrep -f "python3 train/train_spec.py" > /dev/null; do
    sleep 30
  done
}
echo "[chain] 等待 r=1 结束..."
wait_for_r1
echo "[chain] r=1 已结束，开始 r=2 $(date '+%H:%M:%S')"

python3 train/train_spec.py \
  --corpus thuc --r 2 --blocks 5 --tokens 300000000 \
  --vocab 4000 --batch 128 --eval-every 2000 --patience 3 --eval-nb 32 \
  --out /root/exp/results/upper_r2.jsonl \
  > /root/exp/logs/upper_r2.log 2>&1
echo "[chain] r=2 结束 $(date '+%H:%M:%S')，开始 r=4"

python3 train/train_spec.py \
  --corpus thuc --r 4 --blocks 5 --tokens 300000000 \
  --vocab 4000 --batch 128 --eval-every 2000 --patience 3 --eval-nb 32 \
  --out /root/exp/results/upper_r4.jsonl \
  > /root/exp/logs/upper_r4.log 2>&1
echo "[chain] 全部结束 $(date '+%H:%M:%S')"
