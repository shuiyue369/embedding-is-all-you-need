#!/bin/bash
set -e
cd /root/semantic_pyramid/minimind_conv
source /root/ai-env.sh
export PYTHONPATH=/root/cm2/pylibs
echo "START $(date -Is)"
python train.py --model transformer_baseline --micro_batch_size 4 --grad_accumulation 4 --out_dir runs --run_name transformer_baseline > logs/train_transformer_baseline.log 2>&1
echo "BASELINE_DONE $(date -Is)"
python train.py --model semantic_conv_d8 --micro_batch_size 16 --grad_accumulation 1 --out_dir runs --run_name semantic_conv_d8 > logs/train_semantic_conv_d8.log 2>&1
echo "D8_DONE $(date -Is)"
python train.py --model semantic_conv_d16 --micro_batch_size 16 --grad_accumulation 1 --out_dir runs --run_name semantic_conv_d16 > logs/train_semantic_conv_d16.log 2>&1
echo "D16_DONE $(date -Is)"
echo "ALL_DONE $(date -Is)"
