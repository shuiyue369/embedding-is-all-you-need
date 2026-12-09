#!/bin/bash
# 选项 D：继续短周期，但每周期峰值 LR 递减（6e-4 → 0.75× 每周期）
# 理由：重启时 +0.11 的抬升由峰值 LR 造成；递减峰值可以减小破坏、加深退火。
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CYC=1908
DECAY=0.75
CKPT=/root/exp/ckpt/r4rn_full.pt
LOG=/root/exp/logs/r4rn_full.log
CYLOG=/root/exp/logs/r4rn_cycles.log

STEP=$(python3 - <<EOF
import torch
try:
    print(int(torch.load("$CKPT", map_location="cpu", weights_only=False).get("step", 0)))
except Exception:
    print(0)
EOF
)
CUR=$(( STEP / CYC ))
START=$(( CUR + 1 ))
echo "=== 递减峰值链启动：step=$STEP → 从周期 $START 开始  $(date) ===" >> "$CYLOG"

i=$START
while [ "$i" -le 10 ]; do
  PREV=$(( (i - 1) * CYC ))
  TOT=$(( i * CYC ))
  PEAK=$(python3 -c "print(f'{6e-4 * $DECAY ** ($i - 3):.6e}')")
  echo "=== 周期 $i/10: $PREV → $TOT  峰值 $PEAK  $(date) ===" >> "$CYLOG"
  CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
    --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=$((29700 + i)) \
    -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp --row-norm 0.3 \
    --resume --cycle-start "$PREV" --steps "$TOT" \
    --peak-lr "$PEAK" --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
    --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
    --out /root/exp/results/r4rn_full.jsonl --ckpt "$CKPT" \
    >> "$LOG" 2>&1
  echo "=== 周期 $i 结束 rc=$?  $(date) ===" >> "$CYLOG"
  i=$(( i + 1 ))
done
echo "=== 递减峰值链完成  $(date) ===" >> "$CYLOG"
