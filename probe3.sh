#!/bin/bash
echo "=== vocab / data refs in train_gpt2_r.py ==="
grep -n "vocab\|fineweb\|dtype\|uint16\|memmap" /root/exp/code/train_gpt2_r.py | head -25
echo "=== loader file ==="
ls /root/exp/code | grep -i "data\|loader\|fineweb" | head
