#!/bin/bash
# 无人值守执行器（两阶段）
#   阶段1: r=1 长训 1.2B  —— 已完成（marks/STAGE_R1_LONG_COMPLETE）
#   阶段2: r=2 长训 1.2B  —— 同调度（73242 步），用于与 r=1 做"模型上限"对比
cd /root/exp
mkdir -p marks results logs
echo "[runner] 启动 $(date '+%F %H:%M:%S')"

while pgrep -f "train/train_spec.py" > /dev/null; do
  sleep 30
done

if [ ! -f marks/STAGE_R2_LONG_COMPLETE ]; then
  echo "[runner] 开始 r=2 长训 $(date '+%F %H:%M:%S')"
  python3 train/train_spec.py \
    --corpus thuc --r 2 --blocks 5 --tokens 1200000000 \
    --vocab 4000 --batch 128 --eval-every 2000 --patience 3 --eval-nb 32 \
    --out results/long_r2.jsonl \
    > logs/long_r2.log 2>&1
  if grep -q "最佳 val_loss" logs/long_r2.log; then
    touch marks/STAGE_R2_LONG_COMPLETE
    echo "[runner] r=2 长训完成 $(date '+%F %H:%M:%S')"
  else
    echo "[runner] r=2 长训异常退出，未打标记 $(date '+%F %H:%M:%S')"
  fi
fi
echo "[runner] 全部结束 $(date '+%F %H:%M:%S')"
