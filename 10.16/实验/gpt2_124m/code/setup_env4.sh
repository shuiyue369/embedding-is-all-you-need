#!/bin/bash
# curl 直下 torch 轮子（pip 的下载器被限速，curl 能跑满 140MB/s）
set -x
pkill -f "pip install" ; sleep 2
rm -rf /tmp/pip-*

URL="https://mirrors.aliyun.com/pytorch-wheels/cu121/torch-2.4.1%2Bcu121-cp310-cp310-linux_x86_64.whl"
time curl -L --retry 5 -C - -o /root/torch241.whl "$URL"
ls -lh /root/torch241.whl

python3 -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --trusted-host pypi.tuna.tsinghua.edu.cn /root/torch241.whl

python3 -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --trusted-host pypi.tuna.tsinghua.edu.cn \
  numpy tokenizers tqdm matplotlib transformers datasets python-docx

echo "=== VERIFY ==="
python3 - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "devs", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  gpu{i}: {p.name} {p.total_memory/2**30:.1f} GiB sm_{p.major}{p.minor}")
a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok:", float((a @ a).abs().mean()))
print("flash_sdp:", torch.backends.cuda.flash_sdp_enabled())
try:
    import transformers, tokenizers
    print("transformers", transformers.__version__, "tokenizers", tokenizers.__version__)
except Exception as e:
    print("transformers 导入失败:", e)
EOF
echo "=== DONE4 ==="
