#!/bin/bash
# 周期 7 结束后：先测 micro 大小（2/8/16），选最快的，再跑周期 8-10
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CYC=1908
CKPT=/root/exp/ckpt/r4rn_full.pt
LOG=/root/exp/logs/r4rn_full.log
CYLOG=/root/exp/logs/r4rn_cycles.log

# ---------- 单实例锁（PID 文件） ----------
PIDF=/root/exp/chain_probe.pid
if [ -f "$PIDF" ]; then
  OLDPID=$(cat "$PIDF" 2>/dev/null || echo 0)
  if [ -n "$OLDPID" ] && kill -0 "$OLDPID" 2>/dev/null; then
    echo "=== probe 链：已有实例($OLDPID)在跑，退出  $(date) ===" >> "$CYLOG"
    exit 0
  fi
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT

echo "=== probe 链启动，等待当前训练结束  $(date) ===" >> "$CYLOG"
while pgrep -f "train_gpt2.py --r 4" > /dev/null 2>&1; do sleep 60; done

STEP=$(python3 - <<EOF
import torch
try:
    print(int(torch.load("$CKPT", map_location="cpu", weights_only=False).get("step", 0)))
except Exception:
    print(0)
EOF
)
echo "=== probe：检查点 step=$STEP  $(date) ===" >> "$CYLOG"

# 保存周期 7 终态（如果还没保存）
if [ ! -f /root/exp/ckpt/r4rn_cycle7.pt ]; then
  cp "$CKPT" /root/exp/ckpt/r4rn_cycle7.pt && echo "=== 已保存周期7 检查点  $(date) ===" >> "$CYLOG"
fi

# ---------- 探测 ----------
BEST_MICRO=2
BEST_T=999
for MICRO in 2 8 16; do
  ACC=$(( 512 / MICRO ))
  PL=/tmp/probe_${MICRO}.log
  rm -f "$PL"
  T0=$(date +%s)
  CUDA_VISIBLE_DEVICES=0,1 timeout 900 python3 -m torch.distributed.run \
    --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=$((29850 + MICRO)) \
    -- train_gpt2.py --r 4 --micro "$MICRO" --accum "$ACC" --ddp --row-norm 0.3 \
    --resume --cycle-start "$STEP" --steps $(( STEP + 12 )) \
    --peak-lr 3e-4 --warmup 1 --wd 0.1 --clip 1.0 --seed 1337 \
    --eval-every 100000 --save-every 100000 --data-dir /root/data/fineweb10B \
    --out /tmp/probe.jsonl --ckpt /tmp/probe.pt \
    > "$PL" 2>&1
  T1=$(date +%s)
  # 取日志里倒数 8 个 s/step 的中位数
  MED=$(grep -oE "[0-9]+\.[0-9]+s/step" "$PL" | sed 's/s\/step//' | tail -8 | sort -n | sed -n '4p')
  if [ -z "$MED" ]; then MED=$(grep -oE "[0-9]+\.[0-9]+s/step" "$PL" | sed 's/s\/step//' | tail -1); fi
  echo "=== micro=$MICRO accum=$ACC → ${MED:-NA} s/step（总耗时 $((T1-T0)) s）  $(date) ===" >> "$CYLOG"
  if [ -n "$MED" ]; then
    if python3 -c "import sys; sys.exit(0 if float('$MED') < float('$BEST_T') else 1)"; then
      BEST_T=$MED
      BEST_MICRO=$MICRO
    fi
  fi
done
echo "=== 探测结果：micro=$BEST_MICRO 最快（$BEST_T s/step）  $(date) ===" >> "$CYLOG"

# ---------- 续跑周期 8-10 ----------
ACC=$(( 512 / BEST_MICRO ))
CUR=$(( STEP / CYC ))
START=$(( CUR + 1 ))
echo "=== 从周期 $START 继续，micro=$BEST_MICRO accum=$ACC  $(date) ===" >> "$CYLOG"

i=$START
while [ "$i" -le 10 ]; do
  PREV=$(( (i - 1) * CYC ))
  TOT=$(( i * CYC ))
  echo "=== 周期 $i/10: $PREV → $TOT  峰值 3e-4  micro=$BEST_MICRO  $(date) ===" >> "$CYLOG"
  CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
    --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=$((29750 + i)) \
    -- train_gpt2.py --r 4 --micro "$BEST_MICRO" --accum "$ACC" --ddp --row-norm 0.3 \
    --resume --cycle-start "$PREV" --steps "$TOT" \
    --peak-lr 3e-4 --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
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
echo "=== probe 链完成  $(date) ===" >> "$CYLOG"
