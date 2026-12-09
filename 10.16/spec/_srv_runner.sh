#!/bin/bash
# 无人值守执行器：只在 r=1 长训阶段有效；阶段完成后写标记，watchdog 不再重启。
cd /root/exp
mkdir -p marks results logs
echo "[runner] 启动 $(date '+%F %H:%M:%S')"

# 等待任何已在跑的训练结束（例如当前的 r=2 300M）
while pgrep -f "train/train_spec.py" > /dev/null; do
  sleep 30
done
echo "[runner] 无训练在跑，进入 r=1 长训 $(date '+%F %H:%M:%S')"

if [ ! -f marks/STAGE_R1_LONG_COMPLETE ]; then
  python3 train/train_spec.py \
    --corpus thuc --r 1 --blocks 5 --tokens 1200000000 \
    --vocab 4000 --batch 128 --eval-every 2000 --patience 3 --eval-nb 32 \
    --out results/long_r1.jsonl \
    > logs/long_r1.log 2>&1
  if grep -q "最佳 val_loss" logs/long_r1.log; then
    touch marks/STAGE_R1_LONG_COMPLETE
    echo "[runner] r=1 长训完成 $(date '+%F %H:%M:%S')"
  else
    echo "[runner] r=1 长训异常退出，未打标记（watchdog 会重启）$(date '+%F %H:%M:%S')"
  fi
fi
echo "[runner] 退出 $(date '+%F %H:%M:%S')"
