#!/bin/bash
pkill -f run_10b.sh; pkill -f train_ddp; sleep 3; pkill -9 -f train_ddp; sleep 2
cd /root/convmem
$TR --nproc_per_node=2 --master_port=29620 train_ddp.py --batch 2 --total_tokens 6e5 --eval_interval 40 --eval_iters 3 --log_interval 40 --save_every 1000 --run_name eval_test 2>&1 | grep -E "EVAL|best|step|done" | head -8
echo "exit=$?"
ls -la /root/convmem/runs/eval_test/ 2>/dev/null
