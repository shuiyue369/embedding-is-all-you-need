#!/bin/bash
# wait for the two 30M arms, then launch the 60M confirmation round
cd /root/convmem
echo "[watch] start $(date -u)" >> runs_w2/watcher.log
while pgrep -f 'aux_exp.py.*w2_featpass' > /dev/null || pgrep -f 'aux_exp.py.*w2_auxspatial' > /dev/null; do
  sleep 60
done
echo "[watch] arms done $(date -u)" >> runs_w2/watcher.log
bash run_60m.sh >> runs_w2/watcher.log 2>&1
echo "[watch] 60M launched $(date -u)" >> runs_w2/watcher.log
