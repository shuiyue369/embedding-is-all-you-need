#!/bin/bash
cd /root/memlm
PY=/usr/local/miniconda3/envs/py312/bin/python
COMMON="--train_file /root/data/minipile_train.bin --val_file /root/data/minipile_val.bin --max_steps 20000 --lr 1e-3 --min_lr 1e-5 --warmup 500 --eval_interval 1000 --eval_iters 20 --log_interval 200"
echo "=== [1/3] memory n=20 m=200 L=8 (fast impl) $(date) ==="
$PY train.py --model_type memory --n 20 --m 200 --num_layers 8 --n_head 8 --latent_mult 4 --micro_batch 12 --no_checkpoint $COMMON --run_name minipile_memory_n20_m200_v2
echo "=== [2/3] FFN B d=240 h=952 $(date) ==="
$PY train.py --model_type baseline --n_embd 240 --num_layers 8 --n_head 8 --mlp_hidden 952 $COMMON --run_name minipile_ffn_d240_h952
echo "=== [3/3] FFN A d=400 h=51 $(date) ==="
$PY train.py --model_type baseline --n_embd 400 --num_layers 8 --n_head 8 --mlp_hidden 51 $COMMON --run_name minipile_ffn_d400_h51
echo "=== ALL DONE $(date) ==="
