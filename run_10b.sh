#!/bin/bash
# keep the DDP run alive; resume from last.pt on restart
cd /root/convmem
TR=/usr/local/miniconda3/envs/py312/bin/torchrun
for i in $(seq 1 200); do
  echo "[supervisor] launch $i at $(date)" >> /root/convmem/supervisor.log
  $TR --nproc_per_node=2 --master_port=29600 train_ddp.py \
      --batch 8 --accum 2 --total_tokens 10e9 --lr 6e-4 --min_lr 6e-5 --warmup 2000 \
      --eval_interval 5000 --eval_iters 10 --log_interval 100 \
      --save_every 2000 --resume --run_name convmem_124m_10b_a2 \
      >> /root/convmem/train_10b.log 2>&1
  echo "[supervisor] exited $? at $(date), restarting in 30s" >> /root/convmem/supervisor.log
  sleep 30
done
