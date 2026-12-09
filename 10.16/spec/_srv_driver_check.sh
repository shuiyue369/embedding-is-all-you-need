#!/bin/bash
set -x
export DEBIAN_FRONTEND=noninteractive
echo "=== apt update ==="
apt-get update -qq 2>&1 | tail -5
echo
echo "=== 可用的 nvidia 驱动包 ==="
apt-cache search '^nvidia-driver-[0-9]' 2>/dev/null | sort -t- -k3 -n | tail -12
echo
echo "=== ubuntu-drivers devices ==="
ubuntu-drivers devices 2>&1 | tail -20
echo
echo "=== 当前的 nouveau 状态 ==="
lsmod | grep nouveau || echo "(nouveau 未加载)"
