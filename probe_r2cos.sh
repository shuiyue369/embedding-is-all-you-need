#!/bin/bash
echo "=== r2cos.log eval lines (first 30) ==="
grep -iE "eval|val " /root/exp/logs/r2cos.log | head -30
