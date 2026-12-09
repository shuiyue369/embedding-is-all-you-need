#!/bin/bash
# r=2 · 平均读出 · 顺序切片 · 单条余弦 19080 步（10B token）
# 与 llm.c 的差异仅剩：r=2 行维度、平均读出、独立验证分片
set -u
cd /root/exp/code_v3
export OMP_NUM_THREADS=1
export NCCL_DEBUG=WARN

CKPT=/root/exp/ckpt/r2m.pt
OUT=/root/exp/results/r2m.jsonl
LOG=/root/exp/logs/r2m.log
CYLOG=/root/exp/logs/r2m_cycles.log
FINAL=19080
HOLD=fineweb_train_000099.bin

PIDF=/root/exp/chain_r2m.pid
if [ -f "$PIDF" ]; then
  OLDPID=$(cat "$PIDF" 2>/dev/null || echo 0)
  if [ -n "$OLDPID" ] && kill -0 "$OLDPID" 2>/dev/null; then
    echo "=== r2m：已有实例($OLDPID)在跑，退出  $(date) ===" >> "$CYLOG"
    exit 0
  fi
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT

while pgrep -f "train_gpt2.py --r" > /dev/null 2>&1; do sleep 30; done

RESUME=""
if [ -f "$CKPT" ]; then
  RESUME="--resume"
  echo "=== r2m：检测到检查点，续跑  $(date) ===" >> "$CYLOG"
else
  echo "=== r2m：从零开始 r=2 平均读出 顺序切片 19080 步 峰 6e-4  $(date) ===" >> "$CYLOG"
fi

CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29977 \
  -- train_gpt2.py --r 2 --micro 4 --accum 128 --ddp \
  --mlp-row-bias 1 --row-std 0.08 --data-order seq --readout mean \
  --holdout "$HOLD" \
  $RESUME --cycle-start 0 --steps "$FINAL" \
  --peak-lr 6e-4 --warmup 700 --wd 0.1 --clip 1.0 --seed 1337 \
  --eval-every 200 --save-every 200 --data-dir /root/data/fineweb10B \
  --out "$OUT" --ckpt "$CKPT" \
  >> "$LOG" 2>&1
rc=$?
echo "=== r2m 训练结束 rc=$rc  $(date) ===" >> "$CYLOG"
if [ "$rc" -eq 0 ]; then
  cp "$CKPT" /root/exp/ckpt/r2m_10B.pt && echo "=== r2m 已保存终态  $(date) ===" >> "$CYLOG"
fi
