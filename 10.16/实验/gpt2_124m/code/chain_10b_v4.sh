#!/bin/bash
# 分段峰值 LR 链：
#   周期 1-5（0→5B）：峰值 6e-4
#   周期 6-10（5→10B）：峰值 3e-4（减半）
# 启动时若已有训练在跑，先等它结束，避免抢卡。
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CYC=1908
CKPT=/root/exp/ckpt/r4rn_full.pt
LOG=/root/exp/logs/r4rn_full.log
CYLOG=/root/exp/logs/r4rn_cycles.log
HALVE_AT=5          # 周期 6（5B→6B）起峰值减半

peak_for () {       # $1 = 周期号
  if [ "$1" -le "$HALVE_AT" ]; then echo "6e-4"; else echo "3e-4"; fi
}

# 单实例锁（PID 文件版）：只认链自己的 PID，不受子进程继承影响
PIDF=/root/exp/chain_v4.pid
if [ -f "$PIDF" ]; then
  OLDPID=$(cat "$PIDF" 2>/dev/null || echo 0)
  if [ -n "$OLDPID" ] && [ "$OLDPID" != "$$" ] && kill -0 "$OLDPID" 2>/dev/null; then
    echo "=== v4 链：已有实例(PID $OLDPID)在跑，本实例退出  $(date) ===" >> "$CYLOG"
    exit 0
  fi
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT

echo "=== v4 链启动（等待当前训练结束）  $(date) ===" >> "$CYLOG"
while pgrep -f "train_gpt2.py --r 4" > /dev/null 2>&1; do sleep 60; done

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
echo "=== v4：step=$STEP → 从周期 $START 开始（峰值 $(peak_for $START)）  $(date) ===" >> "$CYLOG"

i=$START
while [ "$i" -le 10 ]; do
  PREV=$(( (i - 1) * CYC ))
  TOT=$(( i * CYC ))
  PEAK=$(peak_for "$i")
  echo "=== 周期 $i/10: $PREV → $TOT  峰值 $PEAK  $(date) ===" >> "$CYLOG"
  CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
    --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=$((29750 + i)) \
    -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp --row-norm 0.3 \
    --resume --cycle-start "$PREV" --steps "$TOT" \
    --peak-lr "$PEAK" --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
    --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
    --out /root/exp/results/r4rn_full.jsonl --ckpt "$CKPT" \
    >> "$LOG" 2>&1
  rc=$?
  echo "=== 周期 $i 结束 rc=$rc  $(date) ===" >> "$CYLOG"
  # 保留周期 7 及以后各周期的终态检查点（供"低温烘焙"假设研究）
  if [ "$rc" -eq 0 ] && [ "$i" -ge 7 ]; then
    SAVE="/root/exp/ckpt/r4rn_cycle${i}.pt"
    cp "$CKPT" "$SAVE" && echo "=== 已保存周期 $i 检查点 → $SAVE ($(du -h "$SAVE" | cut -f1))  $(date) ===" >> "$CYLOG"
  fi
  i=$(( i + 1 ))
done
echo "=== v4 链完成  $(date) ===" >> "$CYLOG"
