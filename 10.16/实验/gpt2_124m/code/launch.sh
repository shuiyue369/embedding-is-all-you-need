#!/bin/bash
# 双卡并行：GPU0 跑 r=1，GPU1 跑 r=4。同数据、同超参、同 schedule。
# 用法: bash launch.sh smoke    # 3 步冒烟
#       bash launch.sh full     # 正式
set -u
MODE=${1:-smoke}
cd /root/exp/code

TOTAL_TOK=${TOTAL_TOK:-300000000}          # 目标 token 数
STEPS=$(( TOTAL_TOK / 524288 ))
if [ "$MODE" = "smoke" ]; then STEPS=3; fi
WARMUP=$(( STEPS * 37 / 1000 )); [ "$WARMUP" -lt 50 ] && WARMUP=50
EVAL_EVERY=$(( STEPS / 12 )); [ "$EVAL_EVERY" -lt 3 ] && EVAL_EVERY=3
SAVE_EVERY=$(( STEPS / 6 )); [ "$SAVE_EVERY" -lt 2 ] && SAVE_EVERY=2

echo "MODE=$MODE STEPS=$STEPS WARMUP=$WARMUP EVAL_EVERY=$EVAL_EVERY SAVE_EVERY=$SAVE_EVERY"

COMMON="--steps $STEPS --peak-lr 6e-4 --warmup $WARMUP --wd 0.1 --clip 1.0 \
--seed 1337 --eval-every $EVAL_EVERY --save-every $SAVE_EVERY --data-dir /root/data/fineweb10B"

mkdir -p /root/exp/results /root/exp/ckpt /root/exp/logs

CUDA_VISIBLE_DEVICES=0 setsid nohup python3 -u train_gpt2.py --r 1 \
  --micro 8 --accum 64 $COMMON \
  --out /root/exp/results/r1_${MODE}.jsonl \
  --ckpt /root/exp/ckpt/r1_${MODE}.pt \
  > /root/exp/logs/r1_${MODE}.log 2>&1 < /dev/null &
echo "  r=1 pid $!"

sleep 5
CUDA_VISIBLE_DEVICES=1 setsid nohup python3 -u train_gpt2.py --r 4 \
  --micro 2 --accum 256 $COMMON \
  --out /root/exp/results/r4_${MODE}.jsonl \
  --ckpt /root/exp/ckpt/r4_${MODE}.pt \
  > /root/exp/logs/r4_${MODE}.log 2>&1 < /dev/null &
echo "  r=4 pid $!"
sleep 3
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
