#!/bin/bash
cd /root/convmem
PY=/usr/local/miniconda3/envs/py312/bin/python
mkdir -p runs_ab
rm -f runs_ab/base.out runs_ab/cos.out
CUDA_VISIBLE_DEVICES=1 $PY -u ab_scan.py --run_name ab_base --tokens 5e7 > runs_ab/base.out 2>&1
CUDA_VISIBLE_DEVICES=1 $PY -u ab_scan.py --cos --run_name ab_cos --tokens 5e7 > runs_ab/cos.out 2>&1
echo ALL_DONE >> runs_ab/base.out
