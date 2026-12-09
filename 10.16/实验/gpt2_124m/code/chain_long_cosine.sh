#!/bin/bash
# 选项 B：从当前检查点起，用「一条长余弦」跑完剩余 token（不再重启）
# 用途：如果短周期反复重启无法继续降低，切换到长退火，贴近 llm.c 的单条余弦轨迹。
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CKPT=/root/exp/ckpt/r4rn_full.pt
LOG=/root/exp/logs/r4rn_full.log
CYLOG=/root/exp/logs/r4rn_cycles.log
TOTAL=19080          # 10B 总步数

STEP=$(python3 - <<EOF
import torch
try:
    print(int(torch.load("$CKPT", map_location="cpu", weights_only=False).get("step", 0)))
except Exception:
    print(0)
EOF
)
echo "=== 长余弦启动：从 step $STEP → $TOTAL  $(date) ===" >> "$CYLOG"

CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29690 \
  -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp --row-norm 0.3 \
  --resume --cycle-start "$STEP" --steps "$TOTAL" \
  --peak-lr 6e-4 --warmup 0 --wd 0.1 --clip 1.0 --seed 1337 \
  --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
  --out /root/exp/results/r4rn_full.jsonl --ckpt "$CKPT" \
  >> "$LOG" 2>&1
echo "=== 长余弦结束 rc=$?  $(date) ===" >> "$CYLOG"
