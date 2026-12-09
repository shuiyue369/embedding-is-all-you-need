#!/bin/bash
cd /root/convmem
TR=/usr/local/miniconda3/envs/py312/bin/torchrun
CFG="--n 24 --m 1008 --stride 24 --layers 12 --heads 26 --d_attn 1664 --channels 4 --batch 4 --accum 4"
SCH="--total_tokens 2e8 --lr 6e-4 --min_lr 6e-5 --warmup 200 --eval_interval 500 --eval_iters 10 --log_interval 200"
run_one () {
  echo "=== $1 (latent_layers=$2 mult=$3) $(date) ===" >> /root/convmem/sweep.log
  $TR --nproc_per_node=2 --master_port=29910 train_ddp.py $CFG --latent_layers $2 --latent $3 \
      $SCH --run_name sweep_$1 --out_dir /root/convmem/runs_sweep >> /root/convmem/sweep.log 2>&1
  echo "[done] $1 $(date)" >> /root/convmem/sweep.log
}
run_one L2_h16 2 4
run_one L3_h16 3 4
run_one L4_h16 4 4
run_one L2_h32 2 8
run_one L3_h32 3 8
echo "=== SWEEP DONE $(date) ===" >> /root/convmem/sweep.log
