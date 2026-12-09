#!/bin/bash
date -u
echo "--- 进程 ---"
ps -eo pid,etime,args | grep "train_gpt2" | grep -v grep | sed 's/--data-dir.*//' | head -4
echo "--- 日志 ---"
wc -l /root/exp/logs/r4rn_full.log
grep -vE "IPv6|W1028" /root/exp/logs/r4rn_full.log | tail -6
echo "--- jsonl ---"
ls -l /root/exp/results/r4rn_full.jsonl 2>/dev/null || echo "  还没有"
echo "--- GPU ---"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
