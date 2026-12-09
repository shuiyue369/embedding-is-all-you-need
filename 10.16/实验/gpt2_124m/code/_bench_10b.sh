#!/bin/bash
# 吞吐基准：r=4 + 行归一化，比较 micro=2 / micro=4 / torch.compile
set -u
cd /root/exp/code
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN
rm -f /tmp/bench_*.jsonl /tmp/bench_*.pt

bench () {   # $1=名字 $2=micro $3=accum $4=额外参数
  local name=$1 micro=$2 accum=$3 extra=${4:-}
  echo "=== $name (micro=$micro accum=$accum $extra) ==="
  CUDA_VISIBLE_DEVICES=0,1 timeout 900 python3 -m torch.distributed.run \
    --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29700 \
    -- train_gpt2.py --r 4 --micro "$micro" --accum "$accum" --ddp --row-norm 0.3 \
    --steps 12 --eval-every 100000 --save-every 100000 --seed 1337 \
    --data-dir /root/data/fineweb10B \
    --out /tmp/bench_$name.jsonl --ckpt /tmp/bench_$name.pt $extra 2>&1 \
    | grep -E "^  step" | tail -2
}

bench m2 2 256
bench m4 4 128
bench m4c 4 128 "--compile"
