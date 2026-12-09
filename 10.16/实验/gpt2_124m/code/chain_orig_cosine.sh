#!/bin/bash
# 【原架构】从零重训，完全对齐 llm.c 官方排程（一条余弦 19080 步，峰 6e-4，warmup 700）
#   原架构 = 用户的 smallmodel.py 设计（GPT-2 骨架移植版）：
#     · 逐行 gain 的 LayerNorm（n1g/n2g，init 1）—— 用户原本的"行归一化"
#     · MLP 权重共享 + 每行独立偏置（正交初始化）
#     · 混行矩阵 B 单位阵初始化
#     · 无作者自加的 row_normalize（已移除）
#   唯一变量 = 架构（r=4 原架构 vs 标准 GPT-2）
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CKPT=/root/exp/ckpt/r4rn_orig_cos.pt
OUT=/root/exp/results/r4rn_orig_cos.jsonl
LOG=/root/exp/logs/r4rn_orig_cos.log
CYLOG=/root/exp/logs/r4rn_cycles.log
FINAL=19080

PIDF=/root/exp/chain_bigcos.pid
if [ -f "$PIDF" ]; then
  OLDPID=$(cat "$PIDF" 2>/dev/null || echo 0)
  if [ -n "$OLDPID" ] && kill -0 "$OLDPID" 2>/dev/null; then
    echo "=== orig_cos：已有实例($OLDPID)在跑，退出  $(date) ===" >> "$CYLOG"
    exit 0
  fi
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT

echo "=== orig_cos 链启动，等上一轮训练结束  $(date) ===" >> "$CYLOG"
while pgrep -f "train_gpt2.py --r 4" > /dev/null 2>&1; do sleep 60; done

if [ ! -f /root/exp/ckpt/r4rn_cycle10.pt ]; then
  cp /root/exp/ckpt/r4rn_full.pt /root/exp/ckpt/r4rn_cycle10.pt \
    && echo "=== 已保存上一轮 10B 终态 r4rn_cycle10.pt  $(date) ===" >> "$CYLOG"
fi

RESUME=""
if [ -f "$CKPT" ]; then
  RESUME="--resume"
  echo "=== orig_cos：检测到检查点，续跑  $(date) ===" >> "$CYLOG"
else
  echo "=== orig_cos：从零开始【原架构】一条余弦 19080 步 峰 6e-4 warmup 700  $(date) ===" >> "$CYLOG"
fi

CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29870 \
  -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp \
  --mlp-row-bias 1 \
  $RESUME --cycle-start 0 --steps "$FINAL" \
  --peak-lr 6e-4 --warmup 700 --wd 0.1 --clip 1.0 --seed 1337 \
  --eval-every 200 --save-every 200 --data-dir /root/data/fineweb10B \
  --out "$OUT" --ckpt "$CKPT" \
  >> "$LOG" 2>&1
rc=$?
echo "=== orig_cos 训练结束 rc=$rc  $(date) ===" >> "$CYLOG"
if [ "$rc" -eq 0 ]; then
  cp "$CKPT" /root/exp/ckpt/r4rn_orig_cos_10B.pt \
    && echo "=== orig_cos 已保存终态 r4rn_orig_cos_10B.pt  $(date) ===" >> "$CYLOG"
fi
echo "=== orig_cos 链完成  $(date) ===" >> "$CYLOG"
