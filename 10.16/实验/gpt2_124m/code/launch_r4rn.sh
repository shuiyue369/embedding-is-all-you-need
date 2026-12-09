#!/bin/bash
# r=4 + 行归一化（γ=0.3），双卡 DDP，1B token（前 10% 语料，1908 步）。
# 572 步处的检查点可与已完成的 r=1（572 步, val 4.9681）直接比较。
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

rm -f /root/exp/results/r4rn_full.jsonl

CUDA_VISIBLE_DEVICES=0,1 setsid nohup python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29541 \
  -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp --row-norm 0.3 \
  --steps 1908 --peak-lr 6e-4 --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
  --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
  --out /root/exp/results/r4rn_full.jsonl --ckpt /root/exp/ckpt/r4rn_full.pt \
  > /root/exp/logs/r4rn_full.log 2>&1 < /dev/null &

sleep 90
echo "=== 启动确认 ==="
grep -vE "IPv6|^W1028" /root/exp/logs/r4rn_full.log | tail -6
echo "=== GPU ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
