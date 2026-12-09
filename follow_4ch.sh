#!/bin/bash
# live view of the 4-channel 124.35M run
LOG=/root/convmem/train_4ch.log
echo "watching $LOG  (Ctrl-C to stop)"
echo
tail -n 6 "$LOG"
echo "---- live ----"
tail -f -n 0 "$LOG" | grep --line-buffered -E "step +[0-9]+ \||EVAL|saved|Error|Traceback"
