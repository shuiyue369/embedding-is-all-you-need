#!/bin/bash
set -e
cd /root/semantic_pyramid/minimind_conv
source /root/ai-env.sh
export PYTHONPATH=/root/cm2/pylibs
echo "CCT_START $(date -Is)"
python train.py --model conv_compression_transformer --micro_batch_size 16 --grad_accumulation 1 --out_dir runs --run_name conv_compression_transformer > logs/train_cct.log 2>&1
echo "CCT_DONE $(date -Is)"
