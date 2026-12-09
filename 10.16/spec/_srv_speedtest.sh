#!/bin/bash
# 测各镜像的实际下载速度（取同一个大文件的前 20MB）
test_url() {
  local name="$1"; local url="$2"
  local t0=$(date +%s.%N)
  local bytes=$(curl -s --max-time 25 -r 0-20000000 "$url" 2>/dev/null | wc -c)
  local t1=$(date +%s.%N)
  local dt=$(echo "$t1 - $t0" | bc)
  if [ "$bytes" -gt 1000000 ]; then
    local mbps=$(echo "scale=2; $bytes/1048576/$dt" | bc)
    echo "  $name : ${mbps} MB/s  (${bytes} 字节 / ${dt}s)"
  else
    echo "  $name : 失败或太慢 (${bytes} 字节)"
  fi
}
echo "=== 镜像测速（各取 20MB）==="
test_url "tuna    " "https://pypi.tuna.tsinghua.edu.cn/packages/5c/ba/791cffd048fe5b044e620df55267e3e95c0e6e07d50b41e377c03dfc910f/nvidia_cudnn_cu13-9.24.0.43-py3-none-manylinux_2_27_x86_64.whl"
test_url "aliyun  " "https://mirrors.aliyun.com/pypi/packages/5c/ba/791cffd048fe5b044e620df55267e3e95c0e6e07d50b41e377c03dfc910f/nvidia_cudnn_cu13-9.24.0.43-py3-none-manylinux_2_27_x86_64.whl"
test_url "pytorch " "https://download.pytorch.org/whl/cu121/torch-2.4.1%2Bcu121-cp310-cp310-linux_x86_64.whl"
echo
echo "=== 到外网的基础连通/带宽 ==="
curl -s -o /dev/null -w "  speed_download=%{speed_download} B/s  time=%{time_total}s\n" --max-time 20 "https://pypi.tuna.tsinghua.edu.cn/simple/torch/"
