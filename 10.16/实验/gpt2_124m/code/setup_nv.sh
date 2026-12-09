#!/bin/bash
# 给 torch 2.4.1+cu121 补齐 nvidia 运行库（按它的 setup 钉死版本）
set -x
pkill -f "pip install" ; sleep 3

IDX="--index-url https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn"

PKGS="nvidia-cuda-nvrtc-cu12==12.1.105 \
nvidia-cuda-runtime-cu12==12.1.105 \
nvidia-cuda-cupti-cu12==12.1.105 \
nvidia-cudnn-cu12==9.1.0.70 \
nvidia-cublas-cu12==12.1.3.1 \
nvidia-cufft-cu12==11.0.2.54 \
nvidia-curand-cu12==10.3.2.106 \
nvidia-cusolver-cu12==11.4.5.107 \
nvidia-cusparse-cu12==12.1.0.106 \
nvidia-nccl-cu12==2.21.5 \
nvidia-nvtx-cu12==12.1.105 \
nvidia-nvjitlink-cu12==12.1.105 \
triton==3.0.0"

python3 -m pip install --no-deps $IDX $PKGS || \
  python3 -m pip install --no-deps $IDX \
    nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-runtime-cu12 \
    nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-nccl-cu12 triton

echo "=== VERIFY ==="
python3 - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "devs", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  gpu{i}: {p.name} {p.total_memory/2**30:.1f} GiB sm_{p.major}{p.minor}")
a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
b = a @ a
print("bf16 matmul ok:", float(b.abs().mean()))
print("flash_sdp:", torch.backends.cuda.flash_sdp_enabled())
EOF
echo "=== PARAMS ==="
cd /root/exp/code && python3 gpt2_matrix.py
echo "=== DONE5 ==="
