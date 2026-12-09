#!/bin/bash
cd /root/memlm
PY=/usr/local/miniconda3/envs/py312/bin/python
COMMON="--train_file /root/data/minipile_train.bin --val_file /root/data/minipile_val.bin --max_steps 20000 --lr 1e-3 --min_lr 1e-5 --warmup 500 --eval_interval 1000 --eval_iters 20 --log_interval 200"
echo "=== memory n=20 m=300 stride=6 $(date) ==="
$PY train.py --model_type memory --n 20 --m 300 --stride 6 --num_layers 8 --n_head 8 --latent_mult 4 --micro_batch 12 --no_checkpoint $COMMON --run_name minipile_memory_n20_m300_s6
echo "=== DONE $(date) ==="
