#!/bin/bash
# 看护进程 v2：阶段1（r=1 长训）已完成；现在看护阶段2（r=2 长训）。
cd /root/exp
mkdir -p marks logs

while true; do
  sleep 60
  if [ -f marks/STAGE_R2_LONG_COMPLETE ]; then
    continue
  fi
  if ! pgrep -f "train/train_spec.py" > /dev/null && ! pgrep -f "exp/runner2.sh" > /dev/null; then
    echo "[watchdog2] 无训练无 runner，重启 runner2 $(date '+%F %H:%M:%S')" >> logs/watchdog.log
    setsid nohup bash /root/exp/runner2.sh >> /root/exp/logs/runner2.log 2>&1 < /dev/null &
  fi
done
