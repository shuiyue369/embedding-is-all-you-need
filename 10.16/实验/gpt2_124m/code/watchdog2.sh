#!/bin/bash
# 看门狗 v2：每 5 分钟检查；没有链也没有训练时拉起 v4（分段峰值 LR）。
cd /root/exp/code
CYC=1908
CKPT=/root/exp/ckpt/r4rn_full.pt
WLOG=/root/exp/logs/watchdog.log

while true; do
  have_chain=$(pgrep -fc "chain_10b" 2>/dev/null || echo 0)
  have_train=$(pgrep -fc "train_gpt2.py --r 4" 2>/dev/null || echo 0)
  step=$(python3 - <<EOF
import torch
try:
    print(int(torch.load("$CKPT", map_location="cpu", weights_only=False).get("step", 0)))
except Exception:
    print(0)
EOF
)
  if [ "$step" -ge $(( 10 * CYC )) ]; then
    echo "[$(date)] 已完成 10 周期（step=$step），看门狗退出" >> "$WLOG"
    exit 0
  fi
  if [ "$have_chain" -eq 0 ] && [ "$have_train" -eq 0 ]; then
    echo "[$(date)] 空转（step=$step）→ 拉起 final 链" >> "$WLOG"
    setsid nohup bash chain_final_cosine.sh > /dev/null 2>&1 < /dev/null &
    sleep 60
  fi
  sleep 300
done
