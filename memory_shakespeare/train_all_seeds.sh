#!/bin/bash
cd /root/memlm
PY=/usr/local/miniconda3/envs/py312/bin/python
C="--train_file /root/data/minipile_train.bin --val_file /root/data/minipile_val.bin --max_steps 20000 --lr 1e-3 --min_lr 1e-5 --warmup 500 --eval_interval 1000 --eval_iters 20 --log_interval 1000 --cuda_graph --fused_adam"
run () {  # name n m stride layers heads
  for S in 1338 1339; do
    $PY -u train.py --model_type memory --n $2 --m $3 --stride $4 --num_layers $5 --n_head $6 --latent_mult 4 --micro_batch 12 --no_checkpoint --seed $S $C --run_name $1_s$S
  done
}
run minipile_memory_n20_m200_s4  20 200 4  8 8
run minipile_memory_n20_m300_s6  20 300 6  8 8
run minipile_memory_n19_m509_s10 19 509 10 7 19
run minipile_memory_n18_m700_s11 18 700 11 6 9
run minipile_memory_n14_m794_s12 14 794 12 7 7
run minipile_memory_n12_m914_s11 12 914 11 6 6
for S in 1338 1339; do
  $PY -u train.py --model_type baseline --n_embd 240 --num_layers 8 --n_head 8 --mlp_hidden 952 --seed $S --train_file /root/data/minipile_train.bin --val_file /root/data/minipile_val.bin --max_steps 20000 --lr 1e-3 --min_lr 1e-5 --warmup 500 --eval_interval 1000 --eval_iters 20 --log_interval 1000 --cuda_graph --fused_adam --run_name minipile_ffn_d240_h952_s$S
done
echo "=== ALL SEEDS DONE $(date) ==="
