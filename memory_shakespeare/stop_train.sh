#!/bin/bash
pkill -f train_all2.sh
pkill -f "train.py --model_type"
sleep 2
ps aux | grep -c '[t]rain.py'
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
ls -l /root/memlm/runs/minipile_memory_n20_m200/best.pt
