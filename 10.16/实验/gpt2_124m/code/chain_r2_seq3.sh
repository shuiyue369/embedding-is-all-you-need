#!/bin/bash
# r2seq3：等 r2seq2 跑完后，从它的终态热重启，峰值 LR 拉到 2e-3，再做一整轮 10B 余弦
set -u
cd /root/exp/code_v3
export OMP_NUM_THREADS=1
export NCCL_DEBUG=WARN

SRC=/root/exp/ckpt/r2seq2.pt
CKPT=/root/exp/ckpt/r2seq3.pt
OUT=/root/exp/results/r2seq3.jsonl
LOG=/root/exp/logs/r2seq3.log
CYLOG=/root/exp/logs/r2seq3_cycles.log
HOLD=fineweb_train_000099.bin
STEPS_PER_CYCLE=19080

echo "=== r2seq3：等待 r2seq2 结束 $(date) ===" >> "$CYLOG"
while pgrep -f "train_gpt2.py --r" > /dev/null 2>&1; do sleep 60; done
echo "=== r2seq3：GPU 已空出，开始准备 $(date) ===" >> "$CYLOG"

if [ ! -f "$CKPT" ]; then
  cp "$SRC" "$CKPT" || { echo "缺少 r2seq2.pt" >> "$CYLOG"; exit 1; }
fi

START=$(python3 -c "
import torch
ck = torch.load('$CKPT', map_location='cpu', weights_only=False)
print(int(ck.get('step', 0)))
")
FINAL=$((START + STEPS_PER_CYCLE))
echo "=== r2seq3：起点 step $START，跑 $STEPS_PER_CYCLE 步到 $FINAL，峰值 2e-3 $(date) ===" >> "$CYLOG"

CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29991 \
  -- train_gpt2.py --r 2 --micro 4 --accum 128 --ddp \
  --mlp-row-bias 1 --row-std 0.08 --data-order seq --readout res \
  --holdout "$HOLD" \
  --resume --cycle-start "$START" --steps "$FINAL" \
  --peak-lr 2e-3 --warmup 700 --wd 0.1 --clip 1.0 --seed 3131 \
  --eval-every 200 --save-every 200 --data-dir /root/data/fineweb10B \
  --out "$OUT" --ckpt "$CKPT" \
  >> "$LOG" 2>&1
rc=$?
echo "=== r2seq3 训练结束 rc=$rc $(date) ===" >> "$CYLOG"
[ "$rc" -eq 0 ] && cp "$CKPT" /root/exp/ckpt/r2seq3_10B.pt && echo "=== r2seq3 已保存终态 $(date) ===" >> "$CYLOG"
