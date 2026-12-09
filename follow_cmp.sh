#!/bin/bash
# live view of the stride comparison (A: stride 39, B: stride 24)
LOG=/root/convmem/cmp.log
echo "watching $LOG  (Ctrl-C to stop)"
echo "A = stride 39 (38.3% coverage)   B = stride 24 (100% coverage)"
echo
tail -n 6 "$LOG"
echo "---- live ----"
tail -f -n 0 "$LOG" | grep --line-buffered -E "===|EVAL|step +[0-9]+ \||Error|Traceback"
