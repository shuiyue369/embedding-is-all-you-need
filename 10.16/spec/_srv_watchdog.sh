#!/bin/bash
# 看护进程：每 60 秒检查一次。只要「没有训练在跑」「没有 runner 在跑」「阶段未完成」，
# 就重启 runner。阶段完成标记出现后自动停止干预（但自身继续存活，方便人工查看）。
cd /root/exp
mkdir -p marks logs
echo "[watchdog] 启动 $(date '+%F %H:%M:%S')" >> logs/watchdog.log

while true; do
  sleep 60
  if [ -f marks/STAGE_R1_LONG_COMPLETE ]; then
    continue
  fi
  if ! pgrep -f "train/train_spec.py" > /dev/null && ! pgrep -f "spec/_srv_runner\|exp/runner.sh" > /dev/null; then
    echo "[watchdog] 检测到无训练无 runner，重启 runner $(date '+%F %H:%M:%S')" >> logs/watchdog.log
    setsid nohup bash /root/exp/runner.sh >> /root/exp/logs/runner.log 2>&1 < /dev/null &
  fi
done
