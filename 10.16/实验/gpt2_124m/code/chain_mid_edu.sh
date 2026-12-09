#!/bin/bash
# 中训练：从 r2seq2_10B 出发，在 FineWeb-Edu 700M token 上做 2 个 epoch 的余弦退火
set -u
cd /root/exp/code_v3
export OMP_NUM_THREADS=1
export NCCL_DEBUG=WARN

CKPT=/root/exp/ckpt/edu_mid.pt
OUT=/root/exp/results/edu_mid.jsonl
LOG=/root/exp/logs/edu_mid.log
CYLOG=/root/exp/logs/edu_mid_cycles.log
CYCLE_START=37480
STEPS=40150
HOLD=fineweb_train_000099.bin

echo "=== edu_mid 启动 $(date) ===" >> "$CYLOG"

if [ ! -f "$CKPT" ]; then
  cp /root/exp/ckpt/r2seq2_10B.pt "$CKPT"
  echo "=== 已从 r2seq2_10B 复制起点 $(date) ===" >> "$CYLOG"
fi

while pgrep -f "train_gpt2.py --r" > /dev/null 2>&1; do sleep 30; done

CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29995 \
  -- train_gpt2.py --r 2 --micro 4 --accum 128 --ddp \
  --mlp-row-bias 1 --row-std 0.08 --data-order seq --readout res \
  --holdout "$HOLD" \
  --resume --cycle-start "$CYCLE_START" --steps "$STEPS" \
  --peak-lr 2e-4 --warmup 100 --wd 0.1 --clip 1.0 --seed 4242 \
  --eval-every 100 --save-every 100 --data-dir /root/data/edu \
  --out "$OUT" --ckpt "$CKPT" \
  >> "$LOG" 2>&1
rc=$?
echo "=== edu_mid 结束 rc=$rc $(date) ===" >> "$CYLOG"
[ "$rc" -eq 0 ] && cp "$CKPT" /root/exp/ckpt/edu_mid_final.pt
