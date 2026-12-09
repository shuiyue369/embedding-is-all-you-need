#!/bin/bash
pkill -f run_sweep.sh 2>/dev/null
sleep 1
pkill -9 -f train_ddp 2>/dev/null
sleep 3
cd /root/convmem
rm -f sweep.log
setsid nohup bash /root/convmem/run_sweep.sh > /dev/null 2>&1 < /dev/null &
sleep 8
pgrep -fc train_ddp
echo sweep-launched
