#!/bin/bash
pkill -f run_10b.sh 2>/dev/null
sleep 1
pkill -9 -f train_ddp 2>/dev/null
sleep 3
pgrep -fc train_ddp || true
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader
ls -la /root/convmem/runs/convmem_124m_10b_a2/ | tail -3
tail -2 /root/convmem/runs/convmem_124m_10b_a2/train_log.csv
