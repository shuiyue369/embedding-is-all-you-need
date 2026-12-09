#!/bin/bash
# 60M confirmation: best combo on GPU0, matched-schedule GPT-2 on GPU1 (parallel)
cd /root/convmem
PY=/usr/local/miniconda3/envs/py312/bin/python
rm -f runs_w2/w2_combo_60m.out runs_depth/gpt2_60m.out
CUDA_VISIBLE_DEVICES=0 setsid nohup $PY -u aux_exp.py --aux 0.1 --tokens 6e7 --seed 1337 \
    --latent_spatial --run_name w2_combo_60m --out_dir /root/convmem/runs_w2 \
    --eval_every 500 > runs_w2/w2_combo_60m.out 2>&1 < /dev/null &
CUDA_VISIBLE_DEVICES=1 setsid nohup $PY -u depth_exp.py --kind gpt2 --layers 4 \
    --run_name gpt2_60m --total_tokens 6e7 --eval_every 500 \
    --out_dir /root/convmem/runs_depth > runs_depth/gpt2_60m.out 2>&1 < /dev/null &
disown -a
echo launched
