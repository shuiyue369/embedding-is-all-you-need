#!/bin/bash
# 从周期 7 检查点（7B）重训：【满 LR 1e-3】，一条余弦 7B → 10B（3B token）
# 自带发散保护：若 loss 出现 NaN/Inf，自动杀掉并以 6e-4 重跑同一段。
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

SRC=/root/exp/ckpt/r4rn_cycle7.pt
CKPT=/root/exp/ckpt/r4rn_exp1e3.pt
OUT=/root/exp/results/r4rn_exp1e3.jsonl
LOG=/root/exp/logs/r4rn_full.log
CYLOG=/root/exp/logs/r4rn_cycles.log
START=13356
FINAL=19080

PIDF=/root/exp/chain_v6.pid
if [ -f "$PIDF" ]; then
  OLDPID=$(cat "$PIDF" 2>/dev/null || echo 0)
  if [ -n "$OLDPID" ] && kill -0 "$OLDPID" 2>/dev/null; then
    echo "=== v6：已有实例($OLDPID)在跑，退出  $(date) ===" >> "$CYLOG"
    exit 0
  fi
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT

echo "=== v6 链启动（7B 重训，满 LR 1e-3 单条余弦），等主训练结束  $(date) ===" >> "$CYLOG"
while pgrep -f "train_gpt2.py --r 4" > /dev/null 2>&1; do sleep 60; done

cp "$SRC" "$CKPT"

run_train () {
  local PEAK=$1
  local TAG=$2
  CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
    --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29860 \
    -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp --row-norm 0.3 \
    --resume --cycle-start "$START" --steps "$FINAL" \
    --peak-lr "$PEAK" --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
    --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
    --out "$OUT" --ckpt "$CKPT" \
    >> "$LOG" 2>&1 &
  TRAIN_PID=$!
  echo "=== v6 训练启动（$TAG，峰值 $PEAK，pid $TRAIN_PID）  $(date) ===" >> "$CYLOG"
}

snapshot_loop () {
  while kill -0 "$TRAIN_PID" 2>/dev/null; do
    sleep 45
    S=$(grep -oE "step +[0-9]+/${FINAL}" "$LOG" | tail -1 | grep -oE "[0-9]+" | head -1)
    [ -z "${S:-}" ] && continue
    if [ "$S" -ge 15264 ] && [ ! -f /root/exp/ckpt/r4rn_${TAG}_8B.pt ]; then
      cp "$CKPT" "/root/exp/ckpt/r4rn_${TAG}_8B.pt" && echo "=== v6 快照 8B (step $S)  $(date) ===" >> "$CYLOG"
    fi
    if [ "$S" -ge 17172 ] && [ ! -f /root/exp/ckpt/r4rn_${TAG}_9B.pt ]; then
      cp "$CKPT" "/root/exp/ckpt/r4rn_${TAG}_9B.pt" && echo "=== v6 快照 9B (step $S)  $(date) ===" >> "$CYLOG"
    fi
    # 发散保护
    if tail -n 40 "$LOG" | grep -qiE "loss nan|loss inf|CUDA error"; then
      echo "!!! v6 检测到 NaN/Inf，终止 $TAG  $(date)" >> "$CYLOG"
      pkill -f "train_gpt2.py --r 4"; sleep 8
      kill -0 "$TRAIN_PID" 2>/dev/null && kill -9 "$TRAIN_PID" 2>/dev/null
      return 0
    fi
  done
}

# ---- 第一轮：1e-3 ----
TAG=exp1e3
run_train 1e-3 "$TAG"
snapshot_loop
wait "$TRAIN_PID" 2>/dev/null; rc=$?

# 若 1e-3 因发散被终止，回退 6e-4 重跑（从 cycle7 重置）
if tail -n 60 "$LOG" | grep -qiE "loss nan|loss inf|CUDA error"; then
  echo "=== v6 回退：重置到 cycle7，改用 6e-4 重跑  $(date) ===" >> "$CYLOG"
  pkill -f "train_gpt2.py --r 4"; sleep 10
  cp "$SRC" "$CKPT"
  TAG=exp1e3_fallback6e4
  run_train 6e-4 "$TAG"
  snapshot_loop
  wait "$TRAIN_PID" 2>/dev/null; rc=$?
fi

echo "=== v6 训练结束 rc=${rc:-?}  $(date) ===" >> "$CYLOG"
cp "$CKPT" "/root/exp/ckpt/r4rn_${TAG}_10B.pt" 2>/dev/null \
  && echo "=== v6 已保存 10B 终态 r4rn_${TAG}_10B.pt  $(date) ===" >> "$CYLOG"
echo "=== v6 链完成  $(date) ===" >> "$CYLOG"
