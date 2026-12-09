#!/bin/bash
# DDP 双卡冒烟（2 步）。所有输出落盘，便于看真实报错。
set -u
pkill -f "torch.distributed.run" 2>/dev/null
sleep 2
cd /root/exp/code
rm -f /tmp/w2.pt /tmp/ddp2.jsonl /tmp/ddp2.log

export OMP_NUM_THREADS=1
export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

CUDA_VISIBLE_DEVICES=0,1 timeout 420 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29533 \
  -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp --row-norm 0.3 \
  --steps 2 --eval-every 1000 --save-every 2 --seed 1337 \
  --data-dir /root/data/fineweb10B --out /tmp/ddp2.jsonl --ckpt /tmp/w2.pt \
  > /tmp/ddp2.log 2>&1
rc=$?
echo "exit=$rc"
echo "--- 日志（去掉 IPv6 噪声）---"
grep -vE "IPv6|^W1028" /tmp/ddp2.log | tail -25
echo "--- 产物 ---"
ls -l /tmp/w2.pt 2>/dev/null || echo "  未生成检查点"
