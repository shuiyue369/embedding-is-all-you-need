#!/bin/bash
# GPU0 串行队列：r=3 跑完 → r=1 延长到 1144 步 → r=3 延长到 1144 步 → r=2 全程
# 延长用 --resume + --steps 1144：余弦在 573 步从 3.2e-4 重新下降（热重启），
# 与 r=4 的延长完全同一套 schedule，保证可比。
set -u
cd /root/exp/code
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

wait_final () {   # $1=jsonl
  while ! grep -q '"final": true' "$1" 2>/dev/null; do sleep 60; done
}

echo "GPU0: 等 r=3 完成  $(date)"
wait_final /root/exp/results/r3_full.jsonl
echo "GPU0: r=3 完成 → 开始延长 r=1  $(date)"

CUDA_VISIBLE_DEVICES=0 python3 -u train_gpt2.py --r 1 \
  --micro 8 --accum 64 --steps 1144 --peak-lr 6e-4 --warmup 50 --wd 0.1 --clip 1.0 \
  --seed 1337 --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
  --out /root/exp/results/r1_full.jsonl --ckpt /root/exp/ckpt/r1_full.pt --resume \
  >> /root/exp/logs/r1_full.log 2>&1
echo "GPU0: r=1 延长完成  $(date)"

CUDA_VISIBLE_DEVICES=0 python3 -u train_gpt2.py --r 3 \
  --micro 2 --accum 256 --steps 1144 --peak-lr 6e-4 --warmup 50 --wd 0.1 --clip 1.0 \
  --seed 1337 --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
  --out /root/exp/results/r3_full.jsonl --ckpt /root/exp/ckpt/r3_full.pt --resume \
  >> /root/exp/logs/r3_full.log 2>&1
echo "GPU0: r=3 延长完成  $(date)"

CUDA_VISIBLE_DEVICES=0 python3 -u train_gpt2.py --r 2 \
  --micro 4 --accum 128 --steps 1144 --peak-lr 6e-4 --warmup 50 --wd 0.1 --clip 1.0 \
  --seed 1337 --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
  --out /root/exp/results/r2_full.jsonl --ckpt /root/exp/ckpt/r2_full.pt --resume \
  >> /root/exp/logs/r2_full.log 2>&1
echo "GPU0: r=2 完成  $(date)"
