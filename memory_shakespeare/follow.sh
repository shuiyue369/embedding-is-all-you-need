#!/bin/bash
# live feed of the newest training run (one line per step)
LATEST=$(ls -dt /root/memlm/runs/minipile_* 2>/dev/null | head -1)
CSV="$LATEST/train_log.csv"
echo "watching $CSV   (Ctrl-C to stop)"
tail -n 3 "$CSV" | awk -F, '{printf "step %6d | loss %.4f | lr %.2e | %6.1f s\n", $1, $2, $3, $4}'
tail -f -n 0 "$CSV" | awk -F, '{printf "step %6d | loss %.4f | lr %.2e | %6.1f s\n", $1, $2, $3, $4; fflush()}'
