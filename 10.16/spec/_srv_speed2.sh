#!/bin/bash
echo "=== 文件检查 ==="
ls -l /root/exp/data/ 2>/dev/null
echo "pip 缓存: $(du -sh /root/.cache/pip 2>/dev/null | cut -f1)"
echo
speed() {
  name="$1"; url="$2"
  t0=$(date +%s%N)
  b=$(curl -s --max-time 20 -r 0-30000000 "$url" | wc -c)
  t1=$(date +%s%N)
  ms=$(( (t1 - t0) / 1000000 ))
  if [ "$ms" -gt 0 ] && [ "$b" -gt 1000000 ]; then
    kbps=$(( b * 1000 / ms / 1024 ))
    echo "  $name : ${kbps} KB/s  (${b} 字节 / ${ms}ms)"
  else
    echo "  $name : 失败 (${b} 字节 / ${ms}ms)"
  fi
}
echo "=== 单流测速（各取 30MB，25s 上限）==="
CU=packages/5c/ba/791cffd048fe5b044e620df55267e3e95c0e6e07d50b41e377c03dfc910f/nvidia_cudnn_cu13-9.24.0.43-py3-none-manylinux_2_27_x86_64.whl
speed "tuna   " "https://pypi.tuna.tsinghua.edu.cn/$CU"
speed "aliyun " "https://mirrors.aliyun.com/pypi/$CU"
speed "ustc   " "https://mirrors.ustc.edu.cn/pypi/$CU"
speed "pypi   " "https://files.pythonhosted.org/$CU"
