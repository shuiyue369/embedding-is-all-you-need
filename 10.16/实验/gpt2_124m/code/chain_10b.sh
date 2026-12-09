#!/bin/bash
# r=4 + 行归一化：再跑 9B，分 9 个余弦周期（每周期 1B 独立退火）。
# 总计 10 个周期 = 19,080 步 = 10B token（整个 FineWeb sample-10BT 一遍）。
# 每个周期用 --resume 载入上一周期末的检查点，--cycle-start 让 LR 从峰值重启。
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CYC=1908                      # 每周期步数（1B token）
LOG=/root/exp/logs/r4rn_full.log
CYLOG=/root/exp/logs/r4rn_cycles.log

echo "=== 10 周期计划启动  $(date) ===" >> "$CYLOG"

for i in 2 3 4 5 6 7 8 9 10; do
  PREV=$(( (i - 1) * CYC ))
  TOT=$(( i * CYC ))
  echo "=== 周期 $i/10: cycle_start=$PREV  steps=$TOT  $(date) ===" >> "$CYLOG"

  CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
    --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=$((29550 + i)) \
    -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp --row-norm 0.3 \
    --resume --cycle-start "$PREV" --steps "$TOT" \
    --peak-lr 6e-4 --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
    --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
    --out /root/exp/results/r4rn_full.jsonl --ckpt /root/exp/ckpt/r4rn_full.pt \
    >> "$LOG" 2>&1

  rc=$?
  echo "=== 周期 $i/10 结束 rc=$rc  $(date) ===" >> "$CYLOG"
  if [ $rc -ne 0 ]; then
    echo "!!! 周期 $i 异常退出，停止后续周期" >> "$CYLOG"
    exit $rc
  fi
done

echo "=== 全部 10 个周期完成  $(date) ===" >> "$CYLOG"
