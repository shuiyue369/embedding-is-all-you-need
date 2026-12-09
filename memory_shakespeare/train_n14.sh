#!/bin/bash
pkill -f train_toe.sh 2>/dev/null
pkill -f "train.py --model_type" 2>/dev/null
sleep 2
cd /root/memlm
PY=/usr/local/miniconda3/envs/py312/bin/python
COMMON="--train_file /root/data/minipile_train.bin --val_file /root/data/minipile_val.bin --max_steps 20000 --lr 1e-3 --min_lr 1e-5 --warmup 500 --eval_interval 1000 --eval_iters 20 --log_interval 200"
echo "=== n=14 L=7 m=794 stride=12 $(date) ==="
$PY -u train.py --model_type memory --n 14 --m 794 --stride 12 --num_layers 7 --n_head 7 --latent_mult 4 --micro_batch 12 --no_checkpoint $COMMON --run_name minipile_memory_n14_m794_s12
echo "=== DONE $(date) ==="
