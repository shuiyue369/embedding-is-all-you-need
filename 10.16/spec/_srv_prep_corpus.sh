#!/bin/bash
set -e
cd /root/exp/data
mkdir -p THUCNews
[ -f corpus.jsonl ] && mv -f corpus.jsonl THUCNews/corpus.jsonl
rm -f thuc_clean.jsonl
ls -l THUCNews/
echo "=== 行数 ==="
wc -l THUCNews/corpus.jsonl
echo "=== 字符量（用 python 快速统计）==="
python3 - <<'PY'
import json, sys
n=0; chars=0; cats={}
with open('/root/exp/data/THUCNews/corpus.jsonl', encoding='utf-8') as f:
    for line in f:
        try: o=json.loads(line)
        except Exception: continue
        c=o.get('content','') or ''
        n+=1; chars+=len(c)
        k=o.get('cat','?'); cats[k]=cats.get(k,0)+1
print(f'篇数 {n:,}   总字符 {chars:,}  ({chars/1e6:.1f}M)')
print('类别分布:', cats)
PY
