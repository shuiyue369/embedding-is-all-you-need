#!/bin/bash
# 服务器恢复用 bootstrap：自动判断缺什么、补什么，然后启动 r=2 长训。
# 适用两种情况：
#   A) 磁盘保留（/root/exp 还在、torch 还在）-> 直接续跑 r=2 长训
#   B) 磁盘被重置 -> 装驱动、装 torch、等语料上传、再跑
set -u
echo "=========== bootstrap $(date '+%F %H:%M:%S') ==========="

need() { echo "[need] $*"; }

# ---------- 1. 目录 ----------
mkdir -p /root/exp/models /root/exp/train /root/exp/tests \
         /root/exp/data/THUCNews /root/exp/results /root/exp/logs /root/exp/marks

# ---------- 2. NVIDIA 驱动 ----------
if ! command -v nvidia-smi >/dev/null 2>&1; then
  need "安装 nvidia-driver-595-server"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y nvidia-driver-595-server
  modprobe nvidia || true
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[ok] nvidia-smi: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
else
  echo "[FATAL] 驱动安装失败"; exit 1
fi

# ---------- 3. PyTorch ----------
if ! python3 -c "import torch" >/dev/null 2>&1; then
  need "安装 torch 2.4.1+cu121"
  WHEEL=/root/torch-2.4.1+cu121-cp310-cp310-linux_x86_64.whl
  if [ ! -f "$WHEEL" ]; then
    echo "[get] 从 SJTU 镜像下载 torch 轮子（约 761MB，1.2MB/s -> 约 11 分钟）"
    curl -fL -C - --retry 30 --retry-delay 5 -o "$WHEEL" \
      "https://mirror.sjtu.edu.cn/pytorch-wheels/cu121/torch-2.4.1%2Bcu121-cp310-cp310-linux_x86_64.whl"
  fi
  pip3 install --no-cache-dir "$WHEEL" 2>&1 | tail -3
  pip3 install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple/ numpy 2>&1 | tail -2
fi
python3 -c "import torch;print('[ok] torch',torch.__version__,'cuda',torch.cuda.is_available())" || { echo "[FATAL] torch 不可用"; exit 1; }

# ---------- 4. 代码 ----------
if [ ! -f /root/exp/models/rowmodel_spec.py ] || [ ! -f /root/exp/train/train_spec.py ]; then
  need "缺少代码：需要从本地上传 code.tar.gz"
  if [ -f /root/exp/code.tar.gz ]; then
    cd /root/exp && tar -xzf code.tar.gz
  else
    echo "[WAIT] 等待本地执行 scp 上传 code.tar.gz 到 /root/exp/"
    for i in $(seq 1 120); do
      [ -f /root/exp/code.tar.gz ] && break
      sleep 10
    done
    cd /root/exp && tar -xzf code.tar.gz 2>/dev/null || { echo "[FATAL] 代码仍缺失"; exit 1; }
  fi
fi

# ---------- 5. 语料 ----------
N=$(ls /root/exp/data/THUCNews/*.jsonl 2>/dev/null | wc -l)
if [ "$N" -eq 0 ]; then
  need "缺少语料：需要从本地上传 thuc_clean.jsonl.gz（121MB）"
  for i in $(seq 1 240); do
    if [ -f /root/exp/data/corpus.jsonl.gz ]; then
      cd /root/exp/data && gunzip -f corpus.jsonl.gz && mv -f corpus.jsonl THUCNews/corpus.jsonl && break
    elif [ -f /root/exp/data/corpus.jsonl ]; then
      mv -f /root/exp/data/corpus.jsonl /root/exp/data/THUCNews/corpus.jsonl && break
    fi
    sleep 10
  done
fi
LINES=$(wc -l < /root/exp/data/THUCNews/corpus.jsonl 2>/dev/null || echo 0)
echo "[ok] 语料 $LINES 篇"
[ "$LINES" -gt 100000 ] || { echo "[FATAL] 语料不足"; exit 1; }

# ---------- 6. 已完成的阶段不要重跑 ----------
if [ -f /root/exp/marks/STAGE_R2_LONG_COMPLETE ]; then
  echo "[done] r=2 长训已完成，无需再跑"
  exit 0
fi

# ---------- 7. 启动 r=2 长训（后台 + 看护）----------
if pgrep -f "train/train_spec.py" > /dev/null; then
  echo "[skip] 已有训练在跑"
else
  echo "[run] 启动 r=2 长训 $(date '+%F %H:%M:%S')"
  cd /root/exp
  setsid nohup bash -c 'python3 -u train/train_spec.py \
    --corpus thuc --r 2 --blocks 5 --tokens 1200000000 \
    --vocab 4000 --batch 128 --eval-every 2000 --patience 3 --eval-nb 32 \
    --out results/long_r2.jsonl > logs/long_r2.log 2>&1; \
    grep -q "最佳 val_loss" logs/long_r2.log && touch marks/STAGE_R2_LONG_COMPLETE' \
    > /dev/null 2>&1 < /dev/null &
  sleep 5
fi
pgrep -fa "train/train_spec.py" | head -2
echo "=========== bootstrap 结束 ==========="
