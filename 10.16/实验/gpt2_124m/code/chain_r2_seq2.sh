#!/bin/bash
# r2seq2：从「顺序切片」终态检查点（step 18560）热重启，再做一整轮 10B 余弦退火
# 读出保持残差形式（resume 的模型是残差读出训练的，换平均会掉点）
set -u
cd /root/exp/code_v3
export OMP_NUM_THREADS=1
export NCCL_DEBUG=WARN

CKPT=/root/exp/ckpt/r2seq2.pt
OUT=/root/exp/results/r2seq2.jsonl
LOG=/root/exp/logs/r2seq2.log
CYLOG=/root/exp/logs/r2seq2_cycles.log
START=18400
FINAL=37480     # 从 18400 热重启，再跑一整轮 19080 步（10B token）
HOLD=fineweb_train_000099.bin

if [ ! -f "$CKPT" ]; then
  cp /root/exp/ckpt/r2seq.pt "$CKPT" || { echo "缺少 r2seq.pt" >> "$CYLOG"; exit 1; }
  echo "=== r2seq2：已复制 r2seq.pt（step 18560）作为起点  $(date) ===" >> "$CYLOG"
fi

PIDF=/root/exp/chain_r2seq2.pid
if [ -f "$PIDF" ]; then
  OLDPID=$(cat "$PIDF" 2>/dev/null || echo 0)
  if [ -n "$OLDPID" ] && kill -0 "$OLDPID" 2>/dev/null; then
    echo "=== r2seq2：已有实例($OLDPID)在跑，退出  $(date) ===" >> "$CYLOG"
    exit 0
  fi
fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT

while pgrep -f "train_gpt2.py --r" > /dev/null 2>&1; do sleep 30; done

echo "=== r2seq2：热重启 自 step18400 起 19080 步 峰 1e-3 余弦到 0  $(date) ===" >> "$CYLOG"
CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run \
  --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29983 \
  -- train_gpt2.py --r 2 --micro 4 --accum 128 --ddp \
  --mlp-row-bias 1 --row-std 0.08 --data-order seq --readout res \
  --holdout "$HOLD" \
  --resume --cycle-start "$START" --steps "$FINAL" \
  --peak-lr 1e-3 --warmup 700 --wd 0.1 --clip 1.0 --seed 2027 \
  --eval-every 200 --save-every 200 --data-dir /root/data/fineweb10B \
  --out "$OUT" --ckpt "$CKPT" \
  >> "$LOG" 2>&1
rc=$?
echo "=== r2seq2 训练结束 rc=$rc  $(date) ===" >> "$CYLOG"
if [ "$rc" -eq 0 ]; then
  cp "$CKPT" /root/exp/ckpt/r2seq2_10B.pt && echo "=== r2seq2 已保存终态  $(date) ===" >> "$CYLOG"
fi
