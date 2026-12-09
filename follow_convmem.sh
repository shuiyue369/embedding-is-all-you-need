#!/bin/bash
# live view of the DDP run: one line per 100 steps + evals
LOG=/root/convmem/train_10b.log
CSV=$(ls -t /root/convmem/runs/*/train_log.csv 2>/dev/null | head -1)
echo "log: $LOG"
echo "csv: $CSV"
echo "---- last lines ----"
tail -n 6 "$LOG"
echo "---- following (Ctrl-C to stop) ----"
tail -f -n 0 "$LOG" | grep --line-buffered -E "step|EVAL|saved|done|Error"
