#!/bin/bash
cd /root/memlm
if [ -f /root/data/minipile_train.bin ]; then echo "already converted"; exit 0; fi
nohup python3 build_minipile_bytes.py > /root/data/convert.log 2>&1 < /dev/null &
sleep 2
echo "conversion started"
