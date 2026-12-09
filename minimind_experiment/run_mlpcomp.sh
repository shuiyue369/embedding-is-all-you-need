#!/bin/bash
set -e
cd /root/semantic_pyramid/minimind_conv
source /root/ai-env.sh
export PYTHONPATH=/root/cm2/pylibs
echo "MLPCOMP_START $(date -Is)"
python train.py --model mlp_compress_transformer --micro_batch_size 8 --grad_accumulation 2 --out_dir runs --run_name mlp_compress_transformer > logs/train_mlpcomp.log 2>&1
echo "MLPCOMP_DONE $(date -Is)"
