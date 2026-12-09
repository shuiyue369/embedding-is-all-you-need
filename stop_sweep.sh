#!/bin/bash
pkill -f run_sweep.sh 2>/dev/null
sleep 1
pkill -9 -f train_ddp 2>/dev/null
sleep 3
pgrep -fc train_ddp || true
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
