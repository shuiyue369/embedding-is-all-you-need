#!/bin/bash
pkill -f run_10b.sh 2>/dev/null
sleep 1
pkill -9 -f train_ddp 2>/dev/null
sleep 3
cd /root/convmem
rm -f train_10b.log supervisor.log supervisor.out
setsid nohup bash /root/convmem/run_10b.sh > /root/convmem/supervisor.out 2>&1 < /dev/null &
sleep 8
pgrep -fc train_ddp
echo launched
