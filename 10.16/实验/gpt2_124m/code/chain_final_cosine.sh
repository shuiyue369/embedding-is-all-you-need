#!/bin/bash
# 最后一段：从 8B（周期 8 结束）起，一条余弦 3e-4 → 0 跑完到 10B（不再重启）
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CYC=1908
CKPT=/root/exp/ckpt/r4rn_full.pt
LOG=/root/exp/logs/r4rn_full.log
CYLOG=/root/exp/logs/r4rn_cycles.log
PEAK=3e-4                # 最后一条余弦的峰值
FINAL=19080              # 10B 总步数

PIDF=/root/exp/chain_final.pid
if [ -f "$PIDF" ]; then
  OLDPID=$(cat "$PIDF" 2>/dev/null || echo 0)
  if [ -n "$OLDPID" ] && kill -0 "$OLDPID" 2>/dev/null; then
    echo "=== final 链：已有实例($OLDPID)在跑，退出  $(date) ===" >> "$CYLOG"
    exit 0
  fi
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT

echo "=== final 链启动（单条余弦 峰值 $PEAK），等待当前训练结束  $(date) ===" >> "$CYLOG"
while pgrep -f "train_gpt2.py --r 4" > /dev/null 2>&1; do sleep 30; done

STEP=$(python3 - <<EOF
import torch
try:
    print(int(torch.load("$CKPT", map_location="cpu", weights_only=False).get("step", 0)))
except Exception:
    print(0)
EOF
)
echo "=== 当前检查点 step=$STEP  $(date) ===" >> "$CYLOG"

# 保存 8B 处的检查点
if [ "$STEP" -ge 15200 ] && [ ! -f /root/exp/ckpt/r4rn_cycle8.pt ]; then
  cp "$CKPT" /root/exp/ckpt/r4rn_cycle8.pt && echo "=== 已保存 8B 检查点 r4rn_cycle8.pt  $(date) ===" >> "$CYLOG"
fi

echo "=== 单条余弦：$STEP → $FINAL，峰值 $PEAK，warmup 50  $(date) ===" >> "$CYLOG"
CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29790 \
  -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp --row-norm 0.3 \
  --resume --cycle-start "$STEP" --steps "$FINAL" \
  --peak-lr "$PEAK" --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
  --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
  --out /root/exp/results/r4rn_full.jsonl --ckpt "$CKPT" \
  >> "$LOG" 2>&1
rc=$?
echo "=== 单条余弦结束 rc=$rc  $(date) ===" >> "$CYLOG"

if [ "$rc" -eq 0 ]; then
  cp "$CKPT" /root/exp/ckpt/r4rn_cycle10.pt \
    && echo "=== 已保存 10B 终态 r4rn_cycle10.pt  $(date) ===" >> "$CYLOG"
fi
echo "=== final 链完成  $(date) ===" >> "$CYLOG"
