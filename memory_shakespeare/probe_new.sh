#!/bin/bash
echo "=== host ==="
hostname; uname -a | cut -c1-120
echo "=== gpu ==="
nvidia-smi --query-gpu=name,memory.total,utilization.gpu,memory.used --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
echo "=== cpu/mem/disk ==="
nproc; free -g | head -2; df -h / /root 2>/dev/null | tail -2
echo "=== conda envs ==="
ls /usr/local/miniconda3/envs 2>/dev/null
echo "=== root ==="
ls -la /root | head -20
echo "=== big bin files ==="
find /root /data /workspace -maxdepth 4 -name '*.bin' -size +100M 2>/dev/null | head -10
