#!/bin/bash
set -e
cd /root/semantic_pyramid/minimind_conv
source /root/ai-env.sh
export PYTHONPATH=/root/cm2/pylibs
echo "NEW_START $(date -Is)"
python train.py --model semantic_conv_d8_iso_param --micro_batch_size 16 --grad_accumulation 1 --out_dir runs --run_name semantic_conv_d8_iso_param > logs/train_iso.log 2>&1
echo "ISO_DONE $(date -Is)"
python train.py --model semantic_conv_d8_deep24 --micro_batch_size 16 --grad_accumulation 1 --out_dir runs --run_name semantic_conv_d8_deep24 > logs/train_deep24.log 2>&1
echo "DEEP_DONE $(date -Is)"
echo "NEW_ALL_DONE $(date -Is)"
