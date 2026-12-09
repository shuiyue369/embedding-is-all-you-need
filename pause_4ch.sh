#!/bin/bash
pkill -f run_4ch.sh 2>/dev/null
sleep 1
pkill -9 -f train_ddp 2>/dev/null
sleep 3
pgrep -fc train_ddp || true
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
ls -la /root/convmem/runs/convmem_4ch_124m_10b/*.pt | tail -3
tail -1 /root/convmem/runs/convmem_4ch_124m_10b/train_log.csv
