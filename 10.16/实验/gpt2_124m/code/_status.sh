#!/bin/bash
date -u
echo "--- 训练 ---"
tail -n 1 /root/exp/logs/r4_full.log
tail -n 1 /root/exp/logs/r3_full.log
echo "--- 三个队列的等待日志 ---"
for f in chain_r2 chain_x5 chain_core; do
  printf '  %-12s %s\n' "$f" "$(tail -n 1 /root/exp/logs/$f.log 2>/dev/null)"
done
echo "--- GPU ---"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
echo "--- 进程数 ---"
ps -eo args | grep "python3 -u train_gpt2" | grep -v grep | wc -l
