#!/bin/bash
# 换国内镜像重装环境（原 apt 卡在 archive.ubuntu.com）
set -x
pkill -f setup_env.sh
pkill -f "apt-get install"
pkill -f "apt-get update"
sleep 2

export DEBIAN_FRONTEND=noninteractive

# 1) 换源（阿里云）
for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list; do
  [ -f "$f" ] || continue
  cp "$f" "$f.bak"
  sed -i 's|http://archive.ubuntu.com/ubuntu|https://mirrors.aliyun.com/ubuntu|g' "$f"
  sed -i 's|http://security.ubuntu.com/ubuntu|https://mirrors.aliyun.com/ubuntu|g' "$f"
  sed -i 's|http://cn.archive.ubuntu.com/ubuntu|https://mirrors.aliyun.com/ubuntu|g' "$f"
done
grep -h "^deb" /etc/apt/sources.list | head -3

# 2) 装最小依赖
apt-get update -y
apt-get install -y --no-install-recommends python3-pip python3-venv git curl wget tmux htop unzip

# 3) pip 换清华源
python3 -m pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
python3 -m pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn
python3 -m pip install --upgrade pip setuptools wheel

# 4) torch 2.4.1 + cu121（清华 pytorch 镜像，失败回退官方）
python3 -m pip install torch==2.4.1+cu121 \
  -f https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu121/ \
  || python3 -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121

# 5) 其余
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
print("flash:", torch.backends.cuda.flash_sdp_enabled(),
      "mem_eff:", torch.backends.cuda.mem_efficient_sdp_enabled())
import transformers, tokenizers, numpy
print("transformers", transformers.__version__, "tokenizers", tokenizers.__version__, "numpy", numpy.__version__)
EOF
echo "=== DONE2 ==="
