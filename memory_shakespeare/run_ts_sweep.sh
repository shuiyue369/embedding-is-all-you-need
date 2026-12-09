#!/bin/bash
cd /root/convmem
PY=/usr/local/miniconda3/envs/py312/bin/python
BASE="--model_type memory --data_path data/tinyshakespeare/input.txt --n 14 --m 199 --stride 4 --num_layers 4 --n_head 4 --micro_batch 12 --no_checkpoint --max_steps 2000 --eval_interval 100 --eval_iters 20 --log_interval 500"

pair () {  # gpu0_cfg gpu1_cfg
  echo "=== pair: $1 | $2  $(date) ===" >> /root/convmem/ts_sweep.log
  local cfg0=($1); local cfg1=($2)
  CUDA_VISIBLE_DEVICES=0 $PY -u train.py $BASE --latent_layers ${cfg0[0]} --latent_mult ${cfg0[1]} --run_name ${cfg0[2]} >> /root/convmem/ts_${cfg0[2]}.log 2>&1 &
  local p0=$!
  CUDA_VISIBLE_DEVICES=1 $PY -u train.py $BASE --latent_layers ${cfg1[0]} --latent_mult ${cfg1[1]} --run_name ${cfg1[2]} >> /root/convmem/ts_${cfg1[2]}.log 2>&1 &
  local p1=$!
  wait $p0 $p1
  echo "[pair done] $(date)" >> /root/convmem/ts_sweep.log
}

pair "2 4 ts_L2_h16" "3 4 ts_L3_h16"
pair "4 4 ts_L4_h16" "2 8 ts_L2_h32"
pair "3 8 ts_L3_h32" "4 8 ts_L4_h32"
echo "=== TS SWEEP DONE $(date) ===" >> /root/convmem/ts_sweep.log
