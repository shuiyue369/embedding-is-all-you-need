#!/bin/bash
# 从周期 7 检查点起，峰值 LR 减半（1.5e-4）重跑周期 8-10
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CYC=1908
CKPT=/root/exp/ckpt/r4rn_full.pt
LOG=/root/exp/logs/r4rn_full.log
CYLOG=/root/exp/logs/r4rn_cycles.log
PEAK=1.5e-4          # 峰值减半（原 3e-4）

PIDF=/root/exp/chain_v5.pid
if [ -f "$PIDF" ]; then
  OLDPID=$(cat "$PIDF" 2>/dev/null || echo 0)
  if [ -n "$OLDPID" ] && kill -0 "$OLDPID" 2>/dev/null; then
    echo "=== v5 链：已有实例($OLDPID)在跑，退出  $(date) ===" >> "$CYLOG"
    exit 0
  fi
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT

echo "=== v5 链启动（峰值 $PEAK），等待当前训练结束  $(date) ===" >> "$CYLOG"
while pgrep -f "train_gpt2.py --r 4" > /dev/null 2>&1; do sleep 30; done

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
echo "=== v5：step=$STEP → 从周期 $START 开始，峰值 $PEAK  $(date) ===" >> "$CYLOG"

i=$START
while [ "$i" -le 10 ]; do
  PREV=$(( (i - 1) * CYC ))
  TOT=$(( i * CYC ))
  echo "=== 周期 $i/10: $PREV → $TOT  峰值 $PEAK (v5)  $(date) ===" >> "$CYLOG"
  CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
    --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=$((29760 + i)) \
    -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp --row-norm 0.3 \
    --resume --cycle-start "$PREV" --steps "$TOT" \
    --peak-lr "$PEAK" --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
    --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
    --out /root/exp/results/r4rn_full.jsonl --ckpt "$CKPT" \
    >> "$LOG" 2>&1
  rc=$?
  echo "=== 周期 $i 结束 rc=$rc  $(date) ===" >> "$CYLOG"
  if [ "$rc" -eq 0 ] && [ "$i" -ge 8 ]; then
    cp "$CKPT" "/root/exp/ckpt/r4rn_cycle${i}.pt" \
      && echo "=== 已保存周期 $i 检查点  $(date) ===" >> "$CYLOG"
  fi
  i=$(( i + 1 ))
done
echo "=== v5 链完成  $(date) ===" >> "$CYLOG"
