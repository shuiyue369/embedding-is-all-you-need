#!/bin/bash
cd /root/memlm
PY=/usr/local/miniconda3/envs/py312/bin/python
C="--train_file /root/data/minipile_train.bin --val_file /root/data/minipile_val.bin --max_steps 400 --eval_interval 400 --eval_iters 5 --log_interval 100"
M="--model_type memory --n 14 --m 794 --stride 12 --num_layers 7 --n_head 7 --latent_mult 4 --micro_batch 12 --no_checkpoint"
echo "== eager fp16 + fused"
$PY -u train.py $M $C --fused_adam --run_name g0 2>&1 | grep -E "step|done"
echo "== cuda graph bf16"
$PY -u train.py $M $C --cuda_graph --fused_adam --run_name g1 2>&1 | grep -E "step|done|Error|error"
