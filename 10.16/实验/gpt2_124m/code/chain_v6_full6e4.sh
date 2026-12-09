#!/bin/bash
# 从周期 7 检查点（7B）重训：满 LR 6e-4，一条余弦 7B → 10B（3B token），不分周期
# 独立检查点/记录，不覆盖主实验的 10B 结果。每 1B 自动快照。
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

SRC=/root/exp/ckpt/r4rn_cycle7.pt
CKPT=/root/exp/ckpt/r4rn_exp60.pt
OUT=/root/exp/results/r4rn_exp60.jsonl
LOG=/root/exp/logs/r4rn_full.log
CYLOG=/root/exp/logs/r4rn_cycles.log
PEAK=6e-4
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

echo "=== v6 链启动（7B 重训，满 LR $PEAK 单条余弦），等主训练结束  $(date) ===" >> "$CYLOG"
while pgrep -f "train_gpt2.py --r 4" > /dev/null 2>&1; do sleep 60; done

cp "$SRC" "$CKPT"
echo "=== v6：已把 cycle7 复制为 $CKPT，开始 13356 → 19080，峰值 $PEAK  $(date) ===" >> "$CYLOG"

# 后台快照：按日志里的 step 编号，每跨 1B 存一份
(
  while true; do
    sleep 45
    S=$(grep -oE "step +[0-9]+/${FINAL}" "$LOG" | tail -1 | grep -oE "[0-9]+" | head -1)
    [ -z "${S:-}" ] && continue
    if [ "$S" -ge 15264 ] && [ ! -f /root/exp/ckpt/r4rn_exp60_8B.pt ]; then
      cp "$CKPT" /root/exp/ckpt/r4rn_exp60_8B.pt && echo "=== v6 快照 8B (step $S)  $(date) ===" >> "$CYLOG"
    fi
    if [ "$S" -ge 17172 ] && [ ! -f /root/exp/ckpt/r4rn_exp60_9B.pt ]; then
      cp "$CKPT" /root/exp/ckpt/r4rn_exp60_9B.pt && echo "=== v6 快照 9B (step $S)  $(date) ===" >> "$CYLOG"
    fi
    kill -0 $$ 2>/dev/null || exit 0
  done
) &

CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29850 \
  -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp --row-norm 0.3 \
  --resume --cycle-start "$START" --steps "$FINAL" \
  --peak-lr "$PEAK" --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
  --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
  --out "$OUT" --ckpt "$CKPT" \
  >> "$LOG" 2>&1
rc=$?
echo "=== v6 训练结束 rc=$rc  $(date) ===" >> "$CYLOG"

if [ "$rc" -eq 0 ]; then
  cp "$CKPT" /root/exp/ckpt/r4rn_exp60_10B.pt \
    && echo "=== v6 已保存 10B 终态 r4rn_exp60_10B.pt  $(date) ===" >> "$CYLOG"
fi
echo "=== v6 链完成  $(date) ===" >> "$CYLOG"
