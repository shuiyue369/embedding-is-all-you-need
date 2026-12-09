#!/bin/bash
cd /root/memlm
PY=/usr/local/miniconda3/envs/py312/bin/python
COMMON="--train_file /root/data/minipile_train.bin --val_file /root/data/minipile_val.bin --max_steps 20000 --lr 1e-3 --min_lr 1e-5 --warmup 500 --eval_interval 1000 --eval_iters 20 --log_interval 200"
echo "=== n=12 L=6 m=914 stride=11 $(date) ==="
$PY -u train.py --model_type memory --n 12 --m 914 --stride 11 --num_layers 6 --n_head 6 --latent_mult 4 --micro_batch 12 --no_checkpoint $COMMON --run_name minipile_memory_n12_m914_s11
echo "=== DONE $(date) ==="
