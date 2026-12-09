#!/bin/bash
# 消融：r=4 只保留三个核心机制（row_emb + 多维注意力 + 残差读出），
# 去掉 bq/bk/bv、n1g/n2g、Bp 这些额外的每行参数。参数增量从 +0.269% 降到 +0.0025%。
# 触发：r=2 写出 final 记录后，在 GPU0 上启动。
set -u
cd /root/exp/code
REF=/root/exp/results/r2_full.jsonl

echo "等待 r=2 完成…  $(date)"
while ! grep -q '"final": true' "$REF" 2>/dev/null; do sleep 60; done
echo "r=2 完成，启动 r4core  $(date)"

CUDA_VISIBLE_DEVICES=0 setsid nohup python3 -u train_gpt2.py --r 4 \
  --micro 2 --accum 256 --no-extra \
  --steps 572 --peak-lr 6e-4 --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
  --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
  --out /root/exp/results/r4core_full.jsonl \
  --ckpt /root/exp/ckpt/r4core_full.pt --resume \
  > /root/exp/logs/r4core_full.log 2>&1 < /dev/null &
echo "  r4core pid $!"
sleep 5
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
