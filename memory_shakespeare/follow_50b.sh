#!/bin/bash
# live view of the 50M stride-(4,9) run
LOG=/root/convmem/train50b.log
echo "watching $LOG  (Ctrl-C to stop)"
echo "config: n=28 m=316 strides=(4,9) L=4 C=6 | batch 8/GPU | lr 1e-3"
echo
tail -n 5 "$LOG" 2>/dev/null
echo "---- live ----"
tail -f -n 0 "$LOG" | grep --line-buffered -E "step|RESULT|Error|Traceback|OOM"
