#!/bin/bash
echo "=== 多源测速（每个 12 秒，看稳定速率）==="
t() {
  name="$1"; url="$2"
  a=$(cat /sys/class/net/eth0/statistics/rx_bytes)
  curl -sL --max-time 12 -r 0-50000000 "$url" -o /dev/null
  b=$(cat /sys/class/net/eth0/statistics/rx_bytes)
  echo "  $name : $(( (b - a) / 12 / 1024 )) KB/s"
}
t "pytorch-r2 cu121" "https://download-r2.pytorch.org/whl/cu121/torch-2.4.1%2Bcu121-cp310-cp310-linux_x86_64.whl"
t "pytorch    cu121" "https://download.pytorch.org/whl/cu121/torch-2.4.1%2Bcu121-cp310-cp310-linux_x86_64.whl"
t "aliyun  pypi torch" "https://mirrors.aliyun.com/pypi/packages/6b/09/44b7b0f9b1e46a1e9a4f4e1c2e8b0a3bd2e7d8e8a4b4c3c0b2c9f5e0a1d4f/torch-2.4.1-cp310-cp310-manylinux1_x86_64.whl"
t "sjtu pytorch-wheels" "https://mirror.sjtu.edu.cn/pytorch-wheels/cu121/torch-2.4.1%2Bcu121-cp310-cp310-linux_x86_64.whl"
t "nju pytorch-wheels" "https://mirrors.nju.edu.cn/pytorch-wheels/cu121/torch-2.4.1%2Bcu121-cp310-cp310-linux_x86_64.whl"
