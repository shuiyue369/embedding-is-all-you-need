#!/bin/bash
# 【原架构 + 逐行低秩投影】从零，一条余弦 19080 步，峰 6e-4，warmup 700
#   h = wte+wpe;  第 i 行 = h + row_emb[i] + U_i(V_i h)
#   其余与 llm.c 官方排程逐项对齐（bd 1.0 / wd 0.1 / beta 0.9,0.95 / 退火到 0）
set -u
cd /root/exp/code_v3
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CKPT=/root/exp/ckpt/r4rn_lora.pt
OUT=/root/exp/results/r4rn_lora.jsonl
LOG=/root/exp/logs/r4rn_lora.log
CYLOG=/root/exp/logs/r4rn_cycles.log
FINAL=19080

PIDF=/root/exp/chain_lora.pid
if [ -f "$PIDF" ]; then
  OLDPID=$(cat "$PIDF" 2>/dev/null || echo 0)
  if [ -n "$OLDPID" ] && kill -0 "$OLDPID" 2>/dev/null; then
    echo "=== lora_cos：已有实例($OLDPID)在跑，退出  $(date) ===" >> "$CYLOG"
    exit 0
  fi
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT

while pgrep -f "train_gpt2.py --r 4" > /dev/null 2>&1; do sleep 30; done

RESUME=""
if [ -f "$CKPT" ]; then
  RESUME="--resume"
  echo "=== lora_cos：检测到检查点，续跑  $(date) ===" >> "$CYLOG"
else
  echo "=== lora_cos：从零开始（原架构+q16 逐行低秩投影）一条余弦 19080 步 峰 6e-4 warmup 700  $(date) ===" >> "$CYLOG"
fi

CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29890 \
  -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp \
  --mlp-row-bias 1 --row-lora-q 16 --row-std 0.08 \
  $RESUME --cycle-start 0 --steps "$FINAL" \
  --peak-lr 6e-4 --warmup 700 --wd 0.1 --clip 1.0 --seed 1337 \
  --eval-every 200 --save-every 200 --data-dir /root/data/fineweb10B \
  --out "$OUT" --ckpt "$CKPT" \
  >> "$LOG" 2>&1
rc=$?
echo "=== lora_cos 训练结束 rc=$rc  $(date) ===" >> "$CYLOG"
if [ "$rc" -eq 0 ]; then
  cp "$CKPT" /root/exp/ckpt/r4rn_lora_10B.pt \
    && echo "=== lora_cos 已保存终态 r4rn_lora_10B.pt  $(date) ===" >> "$CYLOG"
fi
echo "=== lora_cos 链完成  $(date) ===" >> "$CYLOG"
