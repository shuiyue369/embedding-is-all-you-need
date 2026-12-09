#!/bin/bash
set -e
cd /root/semantic_pyramid/minimind_conv
source /root/ai-env.sh
export PYTHONPATH=/root/cm2/pylibs
echo "MULTICHANNEL_START $(date -Is)"
python train.py --model semantic_conv_d8_multichannel --micro_batch_size 16 --grad_accumulation 1 --out_dir runs --run_name semantic_conv_d8_multichannel > logs/train_multichannel.log 2>&1
echo "MULTICHANNEL_DONE $(date -Is)"
