#!/bin/bash
echo "=== r2cos.log header ==="
head -14 /root/exp/logs/r2cos.log
echo "=== is there a plain gpt2 run? ==="
head -6 /root/exp/logs/gptr2.log; echo ...
tail -4 /root/exp/logs/gptr2.log
echo "=== rank flags in trainer ==="
grep -n "rank\|--r " /root/exp/code/train_gpt2_r.py | head -10
