#!/bin/bash
cd /root/convmem
echo "[rec] waiting for route_base $(date -u)" >> runs_route/watcher.log
while pgrep -f 'route_base_30m' > /dev/null; do sleep 30; done
echo "[rec] route_base done, launching recurs3 $(date -u)" >> runs_route/watcher.log
CUDA_VISIBLE_DEVICES=0 setsid nohup /usr/local/miniconda3/envs/py312/bin/python -u aux_exp.py \
  --route --route_k 2 --route_balance 0.01 --m 726 --stride1 8 --stride2 22 --recur 3 \
  --aux 0.0 --tokens 3e7 --batch 8 --block 1024 --chunk 256 \
  --lr 6e-4 --warmup 200 --eval_every 500 \
  --run_name route_recur3_30m --out_dir /root/convmem/runs_route \
  > /root/convmem/runs_route/route_recur3_30m.out 2>&1 < /dev/null &
disown -a
echo "[rec] launched" >> runs_route/watcher.log
