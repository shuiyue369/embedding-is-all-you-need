#!/bin/bash
# 可学习 γ 版本：从当前检查点续训，完成周期 2 后自动跑 3..10。
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

CYC=1908
LOG=/root/exp/logs/r4rn_full.log
CYLOG=/root/exp/logs/r4rn_cycles.log

echo "=== 可学习 γ 版本启动（从检查点续）  $(date) ===" >> "$CYLOG"

for i in 2 3 4 5 6 7 8 9 10; do
  PREV=$(( (i - 1) * CYC ))
  TOT=$(( i * CYC ))
  echo "=== 周期 $i/10: cycle_start=$PREV steps=$TOT  $(date) ===" >> "$CYLOG"

  CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
    --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=$((29600 + i)) \
    -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp --row-norm 0.3 \
    --resume --cycle-start "$PREV" --steps "$TOT" \
    --peak-lr 6e-4 --warmup 50 --wd 0.1 --clip 1.0 --seed 1337 \
    --eval-every 47 --save-every 47 --data-dir /root/data/fineweb10B \
    --out /root/exp/results/r4rn_full.jsonl --ckpt /root/exp/ckpt/r4rn_full.pt \
    >> "$LOG" 2>&1
  rc=$?
  echo "=== 周期 $i/10 结束 rc=$rc  $(date) ===" >> "$CYLOG"
  if [ $rc -ne 0 ]; then
    echo "!!! 周期 $i 异常退出" >> "$CYLOG"
    exit $rc
  fi
done
echo "=== 全部完成  $(date) ===" >> "$CYLOG"
