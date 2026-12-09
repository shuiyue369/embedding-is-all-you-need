#!/bin/bash
cd /root/convmem
PY=/usr/local/miniconda3/envs/py312/bin/python
ARGS="--route_block --block_v 262 --block_stride 232 --m 726 --stride1 8 --stride2 8 --aux 0.0 --tokens 3e7 --batch 8 --block 1024 --chunk 256 --lr 6e-4 --warmup 200 --eval_every 500 --out_dir /root/convmem/runs_block"
CUDA_VISIBLE_DEVICES=1 setsid nohup $PY -u aux_exp.py $ARGS --block_random --run_name blk_random_30m > runs_block/blk_random_30m.out 2>&1 < /dev/null &
sleep 20
while pgrep -f 'route_recur3_30m' > /dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=0 setsid nohup $PY -u aux_exp.py $ARGS --run_name blk_learned_30m > runs_block/blk_learned_30m.out 2>&1 < /dev/null &
disown -a
