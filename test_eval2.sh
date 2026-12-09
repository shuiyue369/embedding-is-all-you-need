#!/bin/bash
cd /root/convmem
/usr/local/miniconda3/envs/py312/bin/torchrun --nproc_per_node=2 --master_port=29621 train_ddp.py --batch 2 --total_tokens 6e5 --eval_interval 40 --eval_iters 3 --log_interval 40 --save_every 1000 --run_name eval_test 2>&1 | tail -12
