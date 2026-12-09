#!/bin/bash
# GPU1 串行队列：r=4 跑完 572 → 延长到 1144 步。
# 与 GPU0 上 r=1 的延长共用同一套余弦重启动（steps=1144, warmup=50），
# 保证 r=1 / r=4 在 573..1144 段仍然逐 token 对齐、同 schedule。
set -u
cd /root/exp/code
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "GPU1: 等 r=4 完成  $(date)"
while ! grep -q '"final": true' /root/exp/results/r4_full.jsonl 2>/dev/null; do sleep 60; done
echo "GPU1: r=4 完成 → 延长到 1144 步  $(date)"

CUDA_VISIBLE_DEVICES=1 python3 -u train_gpt2.py --r 4 \
  --micro 2 --accum 256 --steps 1144 --peak-lr 6e-4 --warmup 50 --wd 0.1 --clip 1.0 \
  --seed 1337 --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
  --out /root/exp/results/r4_full.jsonl --ckpt /root/exp/ckpt/r4_full.pt --resume \
  >> /root/exp/logs/r4_full.log 2>&1
echo "GPU1: r=4 延长完成  $(date)"
