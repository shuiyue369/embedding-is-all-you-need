#!/bin/bash
echo "=== our metrics ==="
cat /root/convmem/runs/convmem_124m_10b_a2/metrics.jsonl
echo "=== baseline eval cadence ==="
grep -c "\[eval\]" /root/exp/logs/r2cos.log
grep -n "step" /root/exp/logs/r2cos.log | head -5
