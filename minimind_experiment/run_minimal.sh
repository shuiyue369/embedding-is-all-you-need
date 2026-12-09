#!/bin/bash
set -e
cd /root/semantic_pyramid/minimind_conv
source /root/ai-env.sh
export PYTHONPATH=/root/cm2/pylibs
echo "MINIMAL_START $(date -Is)"
python train.py --model semantic_conv_d8_multichannel_minimal --micro_batch_size 4 --grad_accumulation 4 --out_dir runs --run_name semantic_conv_d8_multichannel_minimal > logs/train_multichannel_minimal.log 2>&1
echo "MINIMAL_DONE $(date -Is)"
