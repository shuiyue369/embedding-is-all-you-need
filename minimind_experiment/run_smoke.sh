#!/bin/bash
set -e
cd /root/semantic_pyramid/minimind_conv
source /root/ai-env.sh
export PYTHONPATH=/root/cm2/pylibs
python train.py --model transformer_baseline --smoke --smoke_steps 20 --micro_batch_size 4 --grad_accumulation 4 --gen_tokens 40 --out_dir runs_smoke_demo --run_name smoke_transformer_baseline
python train.py --model semantic_conv_d8 --smoke --smoke_steps 20 --micro_batch_size 16 --grad_accumulation 1 --gen_tokens 40 --out_dir runs_smoke_demo --run_name smoke_semantic_conv_d8
python train.py --model semantic_conv_d16 --smoke --smoke_steps 20 --micro_batch_size 16 --grad_accumulation 1 --gen_tokens 40 --out_dir runs_smoke_demo --run_name smoke_semantic_conv_d16
