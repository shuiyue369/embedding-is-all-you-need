#!/bin/bash
# 实验 B：从周期 7 检查点（7B）起，一条余弦 6e-4 → 0 跑到 10B（llm.c 官方峰值）
# 用独立检查点/记录，不覆盖主实验。
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CKPT=/root/exp/ckpt/r4rn_exp60.pt
SRC=/root/exp/ckpt/r4rn_cycle7.pt
OUT=/root/exp/results/r4rn_exp60.jsonl
LOG=/root/exp/logs/r4rn_full.log
CYLOG=/root/exp/logs/r4rn_cycles.log
PEAK=6e-4
FINAL=19080

PIDF=/root/exp/chain_exp60.pid
if [ -f "$PIDF" ]; then
  OLDPID=$(cat "$PIDF" 2>/dev/null || echo 0)
  if [ -n "$OLDPID" ] && kill -0 "$OLDPID" 2>/dev/null; then
    echo "=== exp60：已有实例($OLDPID)在跑，退出  $(date) ===" >> "$CYLOG"
    exit 0
  fi
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT

echo "=== exp60 链启动（7B→10B 单条余弦 峰值 6e-4），等待主训练结束  $(date) ===" >> "$CYLOG"
while pgrep -f "train_gpt2.py --r 4" > /dev/null 2>&1; do sleep 60; done

cp "$SRC" "$CKPT"
START=$(python3 - <<EOF
import torch
print(int(torch.load("$CKPT", map_location="cpu", weights_only=False).get("step", 0)))
EOF
)
echo "=== exp60：从 step $START 起，峰值 $PEAK，终点 $FINAL  $(date) ===" >> "$CYLOG"

CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29810 \
  -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp --row-norm 0.3 \
  --resume --cycle-start "$START" --steps "$FINAL" \
  --peak-lr "$PEAK" --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
  --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
  --out "$OUT" --ckpt "$CKPT" \
  >> "$LOG" 2>&1
echo "=== exp60 结束 rc=$?  $(date) ===" >> "$CYLOG"
