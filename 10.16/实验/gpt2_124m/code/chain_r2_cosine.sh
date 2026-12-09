#!/bin/bash
# r=2 单条余弦，10B token。留出 fineweb_train_000099.bin 只作验证，绝不参与训练。
set -u
cd /root/exp/code_v3
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CKPT=/root/exp/ckpt/r2seq.pt
OUT=/root/exp/results/r2seq.jsonl
LOG=/root/exp/logs/r2seq.log
CYLOG=/root/exp/logs/r2seq_cycles.log
FINAL=19080
HOLD=fineweb_train_000099.bin

PIDF=/root/exp/chain_r2seq.pid
if [ -f "$PIDF" ]; then
  OLDPID=$(cat "$PIDF" 2>/dev/null || echo 0)
  if [ -n "$OLDPID" ] && kill -0 "$OLDPID" 2>/dev/null; then
    echo "=== r2seq：已有实例($OLDPID)在跑，退出  $(date) ===" >> "$CYLOG"
    exit 0
  fi
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT

while pgrep -f "train_gpt2.py --r" > /dev/null 2>&1; do sleep 30; done

RESUME=""
if [ -f "$CKPT" ]; then
  RESUME="--resume"
  echo "=== r2seq：检测到检查点，续跑  $(date) ===" >> "$CYLOG"
else
  echo "=== r2seq：从零开始 r=2 单条余弦 19080 步 峰 6e-4 warmup 700 留出=$HOLD  $(date) ===" >> "$CYLOG"
fi

CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29910 \
  -- train_gpt2.py --r 2 --micro 4 --accum 128 --ddp \
  --mlp-row-bias 1 --row-std 0.08 --data-order seq \
  --holdout "$HOLD" \
  $RESUME --cycle-start 0 --steps "$FINAL" \
  --peak-lr 6e-4 --warmup 700 --wd 0.1 --clip 1.0 --seed 1337 \
  --eval-every 200 --save-every 200 --data-dir /root/data/fineweb10B \
  --out "$OUT" --ckpt "$CKPT" \
  >> "$LOG" 2>&1
rc=$?
echo "=== r2cos 训练结束 rc=$rc  $(date) ===" >> "$CYLOG"
if [ "$rc" -eq 0 ]; then
  cp "$CKPT" /root/exp/ckpt/r2seq_10B.pt \
    && echo "=== r2cos 已保存终态 r2seq_10B.pt  $(date) ===" >> "$CYLOG"
fi
echo "=== r2cos 链完成  $(date) ===" >> "$CYLOG"
