#!/bin/bash
cd /root/memlm
PY=/usr/local/miniconda3/envs/py312/bin/python
COMMON="--train_file /root/data/minipile_train.bin --val_file /root/data/minipile_val.bin --max_steps 20 --eval_interval 20 --eval_iters 2 --log_interval 5"
echo "=== memory benchmark ==="
$PY train.py --model_type memory --n 20 --m 200 --num_layers 8 --n_head 8 --latent_mult 4 --micro_batch 12 --no_checkpoint $COMMON --run_name bench_mem 2>&1 | grep -E "params|step |done|peak"
echo "=== FFN B benchmark ==="
$PY train.py --model_type baseline --n_embd 240 --num_layers 8 --n_head 8 --mlp_hidden 952 $COMMON --run_name bench_ffn 2>&1 | grep -E "params|step |done|peak"
