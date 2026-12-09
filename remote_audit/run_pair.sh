#!/bin/bash
source /root/ai-env.sh
cd /root/mm26
export MM_CODE=/root/mm26/code
echo "START r1 $(date)" >> runs/pair.log
python -u code/train_pilot.py --arm r1 --steps 9908 --micro 16 --seed 101 --out /root/mm26/runs >> runs/r1.log 2>&1
echo "DONE r1 rc=$? $(date)" >> runs/pair.log
python -u code/train_pilot.py --arm r4 --steps 9908 --micro 8  --seed 101 --out /root/mm26/runs >> runs/r4.log 2>&1
echo "DONE r4 rc=$? $(date)" >> runs/pair.log
echo "PAIR DONE $(date)" >> runs/pair.log
