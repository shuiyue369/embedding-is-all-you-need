#!/bin/bash
# 等价性验证 + 显存/吞吐基准
set -x
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=0
cd /root/exp/code

echo "=== 1. r=1 与 HuggingFace GPT-2 逐位比对 ==="
python3 verify_r1.py 2>&1 | tail -12

echo "=== 2. 显存/吞吐基准 ==="
for cfg in "1 8" "1 16" "4 2" "4 4" "4 8"; do
  set -- $cfg
  python3 bench.py --r $1 --micro $2 2>&1 | tail -2
done

echo "=== 3. 编译后基准 ==="
for cfg in "1 8" "4 4"; do
  set -- $cfg
  python3 bench.py --r $1 --micro $2 --compile 2>&1 | tail -2
done
echo "=== DONE6 ==="
