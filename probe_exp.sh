#!/bin/bash
echo "=== exp/results ==="
ls -la /root/exp/results 2>/dev/null | head -15
echo "=== exp/logs ==="
ls -la /root/exp/logs 2>/dev/null | head -15
echo "=== exp/ckpt ==="
ls -la /root/exp/ckpt 2>/dev/null | head -10
