#!/bin/bash
pkill -f run_4ch.sh 2>/dev/null
sleep 1
pkill -9 -f train_ddp 2>/dev/null
sleep 3
cd /root/convmem
rm -f train_4ch.log supervisor_4ch.log
setsid nohup bash /root/convmem/run_4ch.sh > /dev/null 2>&1 < /dev/null &
sleep 8
pgrep -fc train_ddp
echo launched
