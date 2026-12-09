#!/bin/bash
echo "=== lspci 显卡 ==="
lspci 2>/dev/null | grep -Ei 'vga|3d|display|nvidia' || echo "(lspci 无匹配或不可用)"
echo
echo "=== /proc/driver/nvidia ==="
ls /proc/driver/nvidia 2>&1 | head -5
echo
echo "=== /dev/nvidia* ==="
ls /dev/nvidia* 2>&1 | head -5
echo
echo "=== nvidia 内核模块 ==="
lsmod 2>/dev/null | grep -i nvidia | head -5 || echo "(无 nvidia 模块)"
echo
echo "=== 系统 ==="
. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME"
uname -r
echo
echo "=== CUDA 相关目录 ==="
ls -d /usr/local/cuda* 2>&1 | head -5
echo
echo "=== python 包 ==="
pip3 list 2>/dev/null | head -20
echo
echo "=== 内存/CPU ==="
nproc
free -g | head -2
