#!/bin/bash
echo "=== 验证集与训练集是否真的无重叠（文本哈希）==="
python3 - <<'PY'
import json, hashlib

path = '/root/exp/data/THUCNews/corpus.jsonl'
docs = []
with open(path, encoding='utf-8') as f:
    for line in f:
        try:
            o = json.loads(line)
        except Exception:
            continue
        docs.append(o.get('content', '') or '')

tr, va = docs[:-800], docs[-800:]
htr = {hashlib.md5(d.encode()).hexdigest() for d in tr}
hva = {hashlib.md5(d.encode()).hexdigest() for d in va}
inter = htr & hva

print(f'训练集 {len(tr):,} 篇（去重后唯一 {len(htr):,}）')
print(f'验证集 {len(va):,} 篇（去重后唯一 {len(hva):,}）')
print(f'两者文本完全相同的篇数: {len(inter)}')
print('=> ' + ('无重叠，验证集合法' if not inter else f'有 {len(inter)} 篇重叠！'))

# 再检查子串级：验证集任意一篇是否是训练集某篇的一部分（前 200 字指纹）
fps_tr = set()
for d in tr:
    for i in range(0, max(1, len(d) - 200), 200):
        fps_tr.add(hashlib.md5(d[i:i+200].encode()).hexdigest())
hit = 0
for d in va:
    for i in range(0, max(1, len(d) - 200), 200):
        if hashlib.md5(d[i:i+200].encode()).hexdigest() in fps_tr:
            hit += 1
            break
print(f'验证集中有 {hit}/{len(va)} 篇的 200 字片段出现在训练集里')
PY
echo
echo "=== r=2 进度 ==="
tail -2 /root/exp/logs/upper_r2.log
