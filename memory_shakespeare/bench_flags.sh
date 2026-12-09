#!/bin/bash
cd /root/memlm
PY=/usr/local/miniconda3/envs/py312/bin/python
C="--train_file /root/data/minipile_train.bin --val_file /root/data/minipile_val.bin --max_steps 100 --eval_interval 100 --eval_iters 5 --log_interval 20"
M="--model_type memory --n 14 --m 794 --stride 12 --num_layers 7 --n_head 7 --latent_mult 4 --micro_batch 12 --no_checkpoint"
echo "== baseline"
$PY -u train.py $M $C --run_name b0 2>&1 | grep -E "step   80|done"
echo "== fused adam"
$PY -u train.py $M $C --fused_adam --run_name b1 2>&1 | grep -E "step   80|done"
echo "== compile"
$PY -u train.py $M $C --compile --run_name b2 2>&1 | grep -E "step   80|done"
echo "== compile + fused"
$PY -u train.py $M $C --compile --fused_adam --run_name b3 2>&1 | grep -E "step   80|done"
