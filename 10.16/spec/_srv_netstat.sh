#!/bin/bash
echo "=== pip 临时文件（下载中的轮子）==="
du -sh /tmp/pip-* 2>/dev/null | tail -3
echo
echo "=== 网卡 ==="
IFACE=$(ip route | awk '/default/ {print $5; exit}')
echo "默认网卡: $IFACE"
echo
echo "=== 10 秒实际下载速率 ==="
a=$(cat /sys/class/net/$IFACE/statistics/rx_bytes)
sleep 10
b=$(cat /sys/class/net/$IFACE/statistics/rx_bytes)
echo "  接收: $(( (b - a) / 10 / 1024 )) KB/s"
echo
echo "=== pip 进程 ==="
pgrep -f 'pip3 install' >/dev/null && echo RUNNING || echo ENDED
