#!/bin/bash
cd /root/memlm
PY=/usr/local/miniconda3/envs/py312/bin/python
COMMON="--train_file /root/data/minipile_train.bin --val_file /root/data/minipile_val.bin --max_steps 20000 --lr 1e-3 --min_lr 1e-5 --warmup 500 --eval_interval 1000 --eval_iters 20 --log_interval 400"
for S in 1338 1339; do
  echo "=== memory n18 m700 seed $S $(date) ==="
  $PY -u train.py --model_type memory --n 18 --m 700 --stride 11 --num_layers 6 --n_head 9 --latent_mult 4 --micro_batch 12 --no_checkpoint --seed $S $COMMON --run_name minipile_memory_n18_m700_s11_s$S
  echo "=== FFN-B seed $S $(date) ==="
  $PY -u train.py --model_type baseline --n_embd 240 --num_layers 8 --n_head 8 --mlp_hidden 952 --seed $S $COMMON --run_name minipile_ffn_d240_h952_s$S
done
echo "=== SEEDS DONE $(date) ==="
