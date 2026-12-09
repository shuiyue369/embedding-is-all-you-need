#!/bin/bash
echo "=== 验证集（最后 800 篇）的类别构成 ==="
tail -800 /root/exp/data/THUCNews/corpus.jsonl | python3 -c "
import sys, json, collections
c = collections.Counter(); n = 0; ch = 0
for line in sys.stdin:
    try: o = json.loads(line)
    except Exception: continue
    c[o.get('cat','?')] += 1; n += 1; ch += len(o.get('content','') or '')
print('篇数', n, ' 字符', ch)
print('类别:', dict(c))
"
echo
echo "=== 训练集（前面部分）的类别构成（抽样 3000 行看分布）==="
head -3000 /root/exp/data/THUCNews/corpus.jsonl | python3 -c "
import sys, json, collections
c = collections.Counter()
for line in sys.stdin:
    try: o = json.loads(line)
    except Exception: continue
    c[o.get('cat','?')] += 1
print('前3000行类别:', dict(c))
"
echo
echo "=== r=2 进度 ==="
tail -2 /root/exp/logs/upper_r2.log
