#!/bin/bash
cd /root/convmem
PY=/usr/local/miniconda3/envs/py312/bin/python
BASE="--model_type memory --data_path data/tinyshakespeare/input.txt --n 14 --m 199 --stride 4 --num_layers 4 --n_head 4 --micro_batch 12 --no_checkpoint --max_steps 2000 --eval_interval 200 --eval_iters 20 --log_interval 1000"

pair () {
  echo "=== $1 | $4  seed $7 $(date) ===" >> /root/convmem/ts_sweep2.log
  CUDA_VISIBLE_DEVICES=0 $PY -u train.py $BASE --latent_layers $2 --latent_mult $3 --seed $7 --run_name $1 >> /root/convmem/ts2_$1.log 2>&1 &
  p0=$!
  CUDA_VISIBLE_DEVICES=1 $PY -u train.py $BASE --latent_layers $5 --latent_mult $6 --seed $7 --run_name $4 >> /root/convmem/ts2_$4.log 2>&1 &
  p1=$!
  wait $p0 $p1
}
pair ts_L2_h16_s1337 2 4 ts_L3_h16_s1337 3 4 1337
pair ts_L4_h16_s1337 4 4 ts_L5_h16_s1337 5 4 1337
pair ts_L2_h32_s1337 2 8 ts_L3_h32_s1337 3 8 1337
pair ts_L4_h32_s1337 4 8 ts_L5_h32_s1337 5 8 1337
pair ts_L2_h16_s1338 2 4 ts_L3_h16_s1338 3 4 1338
pair ts_L4_h16_s1338 4 4 ts_L5_h16_s1338 5 4 1338
pair ts_L2_h32_s1338 2 8 ts_L3_h32_s1338 3 8 1338
pair ts_L4_h32_s1338 4 8 ts_L5_h32_s1338 5 8 1338
echo "=== DONE $(date) ===" >> /root/convmem/ts_sweep2.log
