#!/bin/bash
echo "=== 官方 cu121 轮子测速（前 30MB）==="
U1="https://download.pytorch.org/whl/cu121/torch-2.4.1%2Bcu121-cp310-cp310-linux_x86_64.whl"
U2="https://download.pytorch.org/whl/cu124/torch-2.4.1%2Bcu124-cp310-cp310-linux_x86_64.whl"
for u in "$U1" "$U2"; do
  t0=$(date +%s%N)
  b=$(curl -sL --max-time 20 -r 0-30000000 "$u" | wc -c)
  t1=$(date +%s%N)
  ms=$(( (t1 - t0) / 1000000 ))
  kb=$(( b / 1024 ))
  if [ "$ms" -gt 0 ]; then
    echo "  $(echo $u | grep -o 'cu1[0-9][0-9]') : ${kb}KB / ${ms}ms -> $(( kb * 1000 / ms )) KB/s"
  fi
done
echo
echo "=== 语料状态 ==="
ls -l /root/exp/data/
