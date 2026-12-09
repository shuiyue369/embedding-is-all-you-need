#!/bin/bash
# 后训练（SFT）：从 edu_mid_final 出发，在 Alpaca+Dolly 66,985 条上做 10 个 epoch
set -u
cd /root/exp/code_v3
export OMP_NUM_THREADS=1
export NCCL_DEBUG=WARN

CKPT=/root/exp/ckpt/sft.pt
OUT=/root/exp/results/sft.jsonl
LOG=/root/exp/logs/sft.log
CYLOG=/root/exp/logs/sft_cycles.log
CYCLE_START=40150
STEPS=40289          # 10 个 epoch（7.26M token × 10 / 524288 ≈ 139 步）

echo "=== sft 启动 $(date) ===" >> "$CYLOG"
if [ ! -f "$CKPT" ]; then
  if [ ! -f /root/exp/ckpt/edu_mid_final.pt ]; then
    echo "=== 缺少 edu_mid_final.pt，拒绝从随机初始化开始，退出 $(date) ===" >> "$CYLOG"
    exit 1
  fi
  cp /root/exp/ckpt/edu_mid_final.pt "$CKPT"
  echo "=== 已从 edu_mid_final 复制起点 $(date) ===" >> "$CYLOG"
fi

while pgrep -f "train_gpt2.py --r" > /dev/null 2>&1; do sleep 30; done

CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29997 \
  -- train_gpt2.py --r 2 --micro 4 --accum 128 --ddp \
  --mlp-row-bias 1 --row-std 0.08 --data-order seq --readout res \
  --resume --cycle-start "$CYCLE_START" --steps "$STEPS" \
  --peak-lr 1e-4 --warmup 10 --wd 0.1 --clip 1.0 --seed 5151 \
  --eval-every 25 --save-every 25 --data-dir /root/data/sft \
  --out "$OUT" --ckpt "$CKPT" \
  >> "$LOG" 2>&1
rc=$?
echo "=== sft 结束 rc=$rc $(date) ===" >> "$CYLOG"
[ "$rc" -eq 0 ] && cp "$CKPT" /root/exp/ckpt/sft_final.pt
