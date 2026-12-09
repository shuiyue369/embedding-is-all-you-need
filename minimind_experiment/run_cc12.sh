#!/bin/bash
set -e
cd /root/semantic_pyramid/minimind_conv
source /root/ai-env.sh
export PYTHONPATH=/root/cm2/pylibs
echo "CC12_START $(date -Is)"
python train.py --model conv_compress_transformer12 --micro_batch_size 8 --grad_accumulation 2 --out_dir runs --run_name conv_compress_transformer12 > logs/train_cc12.log 2>&1
echo "CC12_DONE $(date -Is)"
