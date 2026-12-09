#!/bin/bash
set -e
cd /root/semantic_pyramid/minimind_conv
source /root/ai-env.sh
export PYTHONPATH=/root/cm2/pylibs
echo "CC_START $(date -Is)"
python train.py --model conv_compress_transformer --micro_batch_size 4 --grad_accumulation 4 --out_dir runs --run_name conv_compress_transformer > logs/train_cc.log 2>&1
echo "CC_DONE $(date -Is)"
