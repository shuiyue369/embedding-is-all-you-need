#!/bin/bash
cd /root/convmem
TR=/usr/local/miniconda3/envs/py312/bin/torchrun
for i in $(seq 1 100); do
  echo "[supervisor] 4ch launch $i at $(date)" >> /root/convmem/supervisor_4ch.log
  $TR --nproc_per_node=2 --master_port=29800 train_ddp.py \
      --n 24 --m 1008 --stride 24 --layers 12 --heads 26 --d_attn 1664 \
      --channels 4 --latent 4 --batch 4 --accum 4 \
      --total_tokens 10e9 --lr 6e-4 --min_lr 6e-5 --warmup 2000 \
      --eval_interval 5000 --eval_iters 10 --log_interval 100 \
      --save_every 4000 --save_at 2e8,5e8,1e9,2e9,5e9,1e10 --resume \
      --run_name convmem_4ch_124m_10b >> /root/convmem/train_4ch.log 2>&1
  echo "[supervisor] exited $? at $(date), restart in 30s" >> /root/convmem/supervisor_4ch.log
  sleep 30
done
