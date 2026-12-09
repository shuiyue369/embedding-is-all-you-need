#!/bin/bash
# 取消 r=3。等当前 r=2(300M) 结束后，对 r=1 做长训（预算 1.2B token ≈ 11 遍），
# 训到过拟合（val 连续 3 个检查点不再改善）为止。
cd /root/exp
mkdir -p results logs

echo "[chain3] 等待当前 r=2 结束..."
while pgrep -f "python3 train/train_spec.py" > /dev/null; do
  sleep 30
done
echo "[chain3] r=2(300M) 已结束 $(date '+%H:%M:%S')，开始 r=1 长训"

python3 train/train_spec.py \
  --corpus thuc --r 1 --blocks 5 --tokens 1200000000 \
  --vocab 4000 --batch 128 --eval-every 2000 --patience 3 --eval-nb 32 \
  --out /root/exp/results/long_r1.jsonl \
  > /root/exp/logs/long_r1.log 2>&1

echo "[chain3] r=1 长训结束 $(date '+%H:%M:%S')"
tail -3 /root/exp/logs/long_r1.log
