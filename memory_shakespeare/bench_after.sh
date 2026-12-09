#!/bin/bash
cd /root/memlm
/usr/local/miniconda3/envs/py312/bin/python profile_mem.py 2>&1 | grep -E "current impl|memory_forward"
