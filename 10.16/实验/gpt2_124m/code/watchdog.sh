#!/bin/bash
# 看门狗：每 5 分钟检查一次，既没有链也没有训练进程时，拉起自愈链。
# 目的：服务器绝不空转。
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CYC=1908
CKPT=/root/exp/ckpt/r4rn_full.pt
WLOG=/root/exp/logs/watchdog.log
CYLOG=/root/exp/logs/r4rn_cycles.log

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
    echo "[$(date)] 已完成 10 个周期（step=$step），看门狗退出" >> "$WLOG"
    exit 0
  fi
  if [ "$have_chain" -eq 0 ] && [ "$have_train" -eq 0 ]; then
    echo "[$(date)] 没有链也没有训练（step=$step）→ 拉起自愈链" >> "$WLOG"
    setsid nohup bash chain_10b_v3.sh > /dev/null 2>&1 < /dev/null &
    sleep 60
  fi
  sleep 300
done
