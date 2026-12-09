#!/bin/bash
pkill -f train_all_seeds.sh 2>/dev/null
pkill -f "train.py --model_type" 2>/dev/null
sleep 2
ps aux | grep -c '[t]rain.py'
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
ls /root/memlm/runs | tail -5
