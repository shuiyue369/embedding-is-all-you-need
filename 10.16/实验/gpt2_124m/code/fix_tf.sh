#!/bin/bash
# transformers 5.x 要求 torch>=2.6，我们是 2.4.1 → 降到 4.44.2
set -x
python3 -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --trusted-host pypi.tuna.tsinghua.edu.cn \
  "transformers==4.44.2" "tokenizers==0.19.1" 2>&1 | tail -4

export HF_ENDPOINT=https://hf-mirror.com
cd /root/exp/code
echo "=== 等价性验证 ==="
python3 verify_r1.py 2>&1 | tail -14
echo "=== DONE7 ==="
