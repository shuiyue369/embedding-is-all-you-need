#!/bin/bash
cd /root/memlm
if [ ! -f /root/data/minipile_train.bin ]; then
  echo "converting parquet -> bytes ..."
  python3 build_minipile_bytes.py
fi
ls -lh /root/data/minipile_*.bin
