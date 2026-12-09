#!/bin/bash
cd /root/convmem
/usr/local/miniconda3/envs/py312/bin/torchrun --nproc_per_node=2 --master_port=29622 train_ddp.py --batch 2 --total_tokens 6e5 --eval_interval 40 --eval_iters 3 --log_interval 40 --save_every 1000 --run_name eval_test > /root/convmem/eval_test.log 2>&1
grep -A 8 "rank1\]: Traceback" /root/convmem/eval_test.log | head -20
grep -m3 "EVAL" /root/convmem/eval_test.log
