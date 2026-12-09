#!/bin/bash
# 方案 A：从零重训，完全对齐 llm.c 官方排程（一条余弦 19080 步，峰 6e-4，warmup 700）
# 唯一变量 = 架构（r=4 + 行归一化 vs 标准 GPT-2）
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CKPT=/root/exp/ckpt/r4rn_bigcos.pt
OUT=/root/exp/results/r4rn_bigcos.jsonl
LOG=/root/exp/logs/r4rn_bigcos.log
CYLOG=/root/exp/logs/r4rn_cycles.log
FINAL=19080

PIDF=/root/exp/chain_bigcos.pid
if [ -f "$PIDF" ]; then
  OLDPID=$(cat "$PIDF" 2>/dev/null || echo 0)
  if [ -n "$OLDPID" ] && kill -0 "$OLDPID" 2>/dev/null; then
    echo "=== bigcos：已有实例($OLDPID)在跑，退出  $(date) ===" >> "$CYLOG"
    exit 0
  fi
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT

echo "=== bigcos 链启动，等当前训练结束  $(date) ===" >> "$CYLOG"
while pgrep -f "train_gpt2.py --r 4" > /dev/null 2>&1; do sleep 60; done

# 顺手把上一轮的 10B 终态存下来（原守护链已被停）
if [ ! -f /root/exp/ckpt/r4rn_cycle10.pt ]; then
  cp /root/exp/ckpt/r4rn_full.pt /root/exp/ckpt/r4rn_cycle10.pt \
    && echo "=== 已保存上一轮 10B 终态 r4rn_cycle10.pt  $(date) ===" >> "$CYLOG"
fi

RESUME=""
if [ -f "$CKPT" ]; then
  RESUME="--resume"
  echo "=== bigcos：检测到已有检查点，续跑  $(date) ===" >> "$CYLOG"
else
  echo "=== bigcos：从随机初始化开始（一条余弦 19080 步，峰 6e-4，warmup 700）  $(date) ===" >> "$CYLOG"
fi

CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29870 \
  -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp --row-norm 0.3 \
  $RESUME --cycle-start 0 --steps "$FINAL" \
  --peak-lr 6e-4 --warmup 700 --wd 0.1 --clip 1.0 --seed 1337 \
  --eval-every 200 --save-every 200 --data-dir /root/data/fineweb10B \
  --out "$OUT" --ckpt "$CKPT" \
  >> "$LOG" 2>&1
rc=$?
echo "=== bigcos 训练结束 rc=$rc  $(date) ===" >> "$CYLOG"
if [ "$rc" -eq 0 ]; then
  cp "$CKPT" /root/exp/ckpt/r4rn_bigcos_10B.pt \
    && echo "=== bigcos 已保存终态 r4rn_bigcos_10B.pt  $(date) ===" >> "$CYLOG"
fi
echo "=== bigcos 链完成  $(date) ===" >> "$CYLOG"
