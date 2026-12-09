#!/bin/bash
pkill -f train_seeds.sh
pkill -f "train.py --model_type"
sleep 2
ps aux | grep -c '[t]rain.py'
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
