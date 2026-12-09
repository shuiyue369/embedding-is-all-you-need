#!/bin/bash
# 从阿里云镜像装 torch 2.4.1+cu121（官方源下载只有 300KB/s）
set -x
pkill -f "pip install torch" ; sleep 2
export PIP_DEFAULT_TIMEOUT=120

python3 -m pip install "torch==2.4.1+cu121" \
  -f https://mirrors.aliyun.com/pytorch-wheels/cu121/ \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --trusted-host pypi.tuna.tsinghua.edu.cn --trusted-host mirrors.aliyun.com

python3 -m pip install numpy tokenizers tqdm matplotlib python-docx transformers datasets

echo "=== VERIFY ==="
python3 - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "devs", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  gpu{i}: {p.name} {p.total_memory/2**30:.1f} GiB sm_{p.major}{p.minor}")
a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
print("bf16 ok", float((a @ a).abs().mean()))
print("flash:", torch.backends.cuda.flash_sdp_enabled())
import transformers, tokenizers
print("transformers", transformers.__version__, "tokenizers", tokenizers.__version__)
EOF
echo "=== DONE3 ==="
