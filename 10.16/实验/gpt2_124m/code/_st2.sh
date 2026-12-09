#!/bin/bash
date -u
echo "--- 日志文件 ---"
ls -l --time-style=+%H:%M:%S /root/exp/logs/r4rn_full.log
echo "--- 进程 CPU ---"
ps -eo pid,etime,time,pcpu,args | grep "train_gpt2.py --r 4" | grep -v grep | awk '{print $1, $2, $3, $4}' | head -3
echo "--- GPU ---"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw --format=csv,noheader
echo "--- 最后 3 行 ---"
tail -n 3 /root/exp/logs/r4rn_full.log
