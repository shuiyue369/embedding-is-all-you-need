#!/bin/bash
cd /root/convmem
TR=/usr/local/miniconda3/envs/py312/bin/torchrun
COMMON="--total_tokens 2e8 --lr 6e-4 --min_lr 6e-5 --warmup 200 --eval_interval 250 --eval_iters 10 --log_interval 100 --save_every 500 --seed 1337"

echo "=== A: stride 39 (buggy, 38.3% coverage) $(date) ==="
$TR --nproc_per_node=2 --master_port=29700 train_ddp.py --batch 8 --accum 2 --stride 39 --out_dir /root/convmem/runs_cmp $COMMON --run_name cmp_s39_200m >> /root/convmem/cmp.log 2>&1

echo "=== B: stride 24 (fixed, 100% coverage) $(date) ==="
$TR --nproc_per_node=2 --master_port=29701 train_ddp.py --batch 4 --accum 4 --stride 24 --out_dir /root/convmem/runs_cmp $COMMON --run_name cmp_s24_200m >> /root/convmem/cmp.log 2>&1

echo "=== COMPARE DONE $(date) ==="
