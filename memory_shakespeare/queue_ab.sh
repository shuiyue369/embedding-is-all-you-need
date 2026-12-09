#!/bin/bash
cd /root/convmem
while pgrep -f 'depth_exp.py --kind gpt2' > /dev/null; do sleep 30; done
CUDA_VISIBLE_DEVICES=1 /usr/local/miniconda3/envs/py312/bin/python -u ab_scan.py --run_name ab_base --tokens 5e7 >> runs_ab/ab.out 2>&1
CUDA_VISIBLE_DEVICES=1 /usr/local/miniconda3/envs/py312/bin/python -u ab_scan.py --cos --run_name ab_cos --tokens 5e7 >> runs_ab/ab.out 2>&1
echo DONE >> runs_ab/ab.out
