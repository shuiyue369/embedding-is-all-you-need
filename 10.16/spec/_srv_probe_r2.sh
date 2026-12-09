#!/bin/bash
# r=2 长训探针：输出固定格式，供本地监控解析。永不返回非零退出码。
F=/root/exp/results/long_r2.jsonl
if [ -f "$F" ]; then N=$(wc -l < "$F"); else N=0; fi
echo "POINTS $N"
if [ -f /root/exp/marks/STAGE_R2_LONG_COMPLETE ]; then echo "MARK_YES"; else echo "MARK_NO"; fi
if pgrep -f "train/train_spec.py" > /dev/null 2>&1; then echo "PROC_RUN"; else echo "PROC_STOP"; fi
echo "PROBE_OK"
