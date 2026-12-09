#!/bin/bash
cd /root/convmem
TR=/usr/local/miniconda3/envs/py312/bin/torchrun
rm -rf runs/rt3
timeout 30 $TR --nproc_per_node=2 --master_port=29610 train_ddp.py --batch 2 --total_tokens 6e6 --eval_interval 5000 --log_interval 20 --save_every 15 --run_name rt3 > /root/convmem/rt3a.log 2>&1
echo "first: exit=$? saved=$(grep -c 'saved checkpoint' /root/convmem/rt3a.log)"
$TR --nproc_per_node=2 --master_port=29611 train_ddp.py --batch 2 --total_tokens 6e6 --eval_interval 5000 --log_interval 20 --save_every 15 --resume --run_name rt3 > /root/convmem/rt3b.log 2>&1
echo "resume: exit=$? resumed=$(grep -c 'resumed from step' /root/convmem/rt3b.log)"
tail -2 /root/convmem/rt3b.log
