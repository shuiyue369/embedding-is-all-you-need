#!/bin/bash
# 自愈链：从检查点算出现在该跑第几周期，一直跑到第 10 周期。
# 任何周期失败后重试一次，仍失败则跳过、继续下一个，绝不空转。
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CYC=1908
CKPT=/root/exp/ckpt/r4rn_full.pt
LOG=/root/exp/logs/r4rn_full.log
CYLOG=/root/exp/logs/r4rn_cycles.log

STEP=$(python3 - <<EOF
import torch
try:
    ck = torch.load("$CKPT", map_location="cpu", weights_only=False)
    print(int(ck.get("step", 0)))
except Exception:
    print(0)
EOF
)
CUR=$(( STEP / CYC ))
START=$(( CUR + 1 ))
echo "=== 自愈链启动：检查点 step=$STEP → 从周期 $START 开始  $(date) ===" >> "$CYLOG"

i=$START
while [ "$i" -le 10 ]; do
  PREV=$(( (i - 1) * CYC ))
  TOT=$(( i * CYC ))
  attempt=0
  while [ "$attempt" -lt 2 ]; do
    attempt=$(( attempt + 1 ))
    echo "=== 周期 $i/10（第 $attempt 次）: $PREV → $TOT  $(date) ===" >> "$CYLOG"
    CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
      --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=$((29650 + i)) \
      -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp --row-norm 0.3 \
      --resume --cycle-start "$PREV" --steps "$TOT" \
      --peak-lr 6e-4 --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
      --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
      --out /root/exp/results/r4rn_full.jsonl --ckpt "$CKPT" \
      >> "$LOG" 2>&1
    rc=$?
    echo "=== 周期 $i 第 $attempt 次结束 rc=$rc  $(date) ===" >> "$CYLOG"
    if [ "$rc" -eq 0 ]; then
      break
    fi
    sleep 30
  done
  i=$(( i + 1 ))
done
echo "=== 自愈链完成（或已跳过失败周期）  $(date) ===" >> "$CYLOG"
