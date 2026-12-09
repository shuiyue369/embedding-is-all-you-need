#!/bin/bash
set -e
cd /root/semantic_pyramid/minimind_conv
source /root/ai-env.sh
export PYTHONPATH=/root/cm2/pylibs
echo "GRADUAL8_START $(date -Is)"
python train.py --model semantic_conv_d8_gradual8 --micro_batch_size 16 --grad_accumulation 1 --out_dir runs --run_name semantic_conv_d8_gradual8 > logs/train_gradual8.log 2>&1
echo "GRADUAL8_DONE $(date -Is)"
