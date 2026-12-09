#!/bin/bash
cd /root/memlm
PY=/usr/local/miniconda3/envs/py312/bin/python
echo "=== 100 steps, toeplitz readout ==="
$PY -u train.py --model_type memory --n 18 --m 700 --stride 11 --num_layers 6 --n_head 9 --latent_mult 4 --micro_batch 12 --no_checkpoint --train_file /root/data/minipile_train.bin --val_file /root/data/minipile_val.bin --max_steps 100 --eval_interval 100 --eval_iters 5 --log_interval 20 --run_name bench_toe 2>&1 | grep -E "step|done"
