#!/bin/bash
# 服务器环境安装（Ubuntu 22.04 裸机 → 可训练）
set -x
export DEBIAN_FRONTEND=noninteractive

echo "=== 1. 系统包 ==="
apt-get update -y
apt-get install -y python3-pip python3-venv git curl wget tmux htop unzip

echo "=== 2. pip 镜像 ==="
python3 -m pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
python3 -m pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn
python3 -m pip install --upgrade pip setuptools wheel

echo "=== 3. torch 2.4.1 + cu121（优先清华镜像，失败回退官方）==="
python3 -m pip install torch==2.4.1+cu121 \
  -f https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu121/ \
  || python3 -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121

echo "=== 4. 其余依赖 ==="
python3 -m pip install numpy tokenizers tqdm matplotlib python-docx datasets

echo "=== 5. 验证 ==="
python3 - <<'EOF'
import torch, numpy, tokenizers
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("gpus", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  gpu{i}: {p.name} {p.total_memory/2**30:.1f} GiB sm_{p.major}{p.minor}")
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
b = a @ a
print("bf16 matmul ok", b.dtype, float(b.abs().mean()))
print("flash-attn kernel available:", torch.backends.cuda.flash_sdp_enabled())
print("numpy", numpy.__version__, "tokenizers", tokenizers.__version__)
EOF
echo "=== DONE ==="
