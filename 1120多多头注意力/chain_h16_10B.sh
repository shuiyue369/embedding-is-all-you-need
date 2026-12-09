#!/bin/bash
# 多头实验：r=2, n_head=16 (hd=48)  第一轮 10B
set -u
cd /root/exp/code_v3
export OMP_NUM_THREADS=1
export NCCL_DEBUG=WARN

CKPT=/root/exp/ckpt/h16_10B.pt
OUT=/root/exp/results/h16_10B.jsonl
LOG=/root/exp/logs/h16_10B.log

CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29916 \
  -- train_gpt2.py --r 2 --micro 4 --accum 128 --ddp --n-head 16 \
  --mlp-row-bias 1 --row-std 0.08 --data-order seq --readout mean \
  --steps 19080 --peak-lr 6e-4 --warmup 700 --wd 0.1 --clip 1.0 \
  --seed 1337 --eval-every 200 --save-every 200 \
  --out "$OUT" --ckpt "$CKPT" >> "$LOG" 2>&1
echo "h16 rc=$? $(date)" >> /root/exp/logs/h16_cycles.log
