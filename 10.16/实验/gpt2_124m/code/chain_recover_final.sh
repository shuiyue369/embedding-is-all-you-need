#!/bin/bash
# 服务器恢复后：接续最后一条余弦（保持原 cycle_start=15264，不让 LR 重新爬）
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CKPT=/root/exp/ckpt/r4rn_full.pt
LOG=/root/exp/logs/r4rn_full.log
CYLOG=/root/exp/logs/r4rn_cycles.log
CYC_START=15264          # 8B 处，保持 LR 相位
FINAL=19080              # 10B
PEAK=3e-4

PIDF=/root/exp/chain_recover.pid
if [ -f "$PIDF" ]; then
  OLDPID=$(cat "$PIDF" 2>/dev/null || echo 0)
  if [ -n "$OLDPID" ] && kill -0 "$OLDPID" 2>/dev/null; then
    echo "=== recover：已有实例($OLDPID)在跑，退出  $(date) ===" >> "$CYLOG"
    exit 0
  fi
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT

while pgrep -f "train_gpt2.py --r 4" > /dev/null 2>&1; do sleep 30; done

STEP=$(python3 - <<EOF
import torch
try:
    print(int(torch.load("$CKPT", map_location="cpu", weights_only=False).get("step", 0)))
except Exception:
    print(0)
EOF
)
echo "=== recover：检查点 step=$STEP，接续余弦 $CYC_START → $FINAL（峰值 $PEAK）  $(date) ===" >> "$CYLOG"

CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29830 \
  -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp --row-norm 0.3 \
  --resume --cycle-start "$CYC_START" --steps "$FINAL" \
  --peak-lr "$PEAK" --warmup 1 --wd 0.1 --clip 1.0 --seed 1337 \
  --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
  --out /root/exp/results/r4rn_full.jsonl --ckpt "$CKPT" \
  >> "$LOG" 2>&1
rc=$?
echo "=== recover 训练结束 rc=$rc  $(date) ===" >> "$CYLOG"
if [ "$rc" -eq 0 ]; then
  cp "$CKPT" /root/exp/ckpt/r4rn_cycle10.pt \
    && echo "=== 已保存 10B 终态 r4rn_cycle10.pt  $(date) ===" >> "$CYLOG"
fi
