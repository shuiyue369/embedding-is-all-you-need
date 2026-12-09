#!/bin/bash
cd /root/exp/code
python3 build_gpt2_docx.py --jsonl-dir /root/exp/results --out /root/exp/results/test2.docx 2>&1 | tail -6
ls -l /root/exp/results/test2.docx 2>/dev/null
