#!/bin/bash
# live training dashboard
while true; do
  clear
  echo "=== $(date '+%H:%M:%S') ==="
  nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
  echo
  for d in /root/memlm/runs/minipile_*; do
    [ -d "$d" ] || continue
    name=$(basename "$d")
    [ -f "$d/train_log.csv" ] && echo "[$name] $(tail -n 1 "$d/train_log.csv")"
    [ -f "$d/metrics.jsonl" ] && echo "    val: $(tail -n 1 "$d/metrics.jsonl" | python3 -c 'import sys,json; r=json.loads(sys.stdin.read()); print("step %d val %.4f ppl %.2f" % (r["step"], r["val_loss"], r["val_ppl"]))' 2>/dev/null)"
  done
  sleep 5
done
