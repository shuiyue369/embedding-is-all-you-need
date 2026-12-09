"""Collect all 30M arms and compare with the transformer baseline at matched steps."""
import glob
import os
import re

BASE = '/root/convmem'


def parse(path):
    pts = {}
    fin = None
    if not os.path.exists(path):
        return pts, fin
    for line in open(path):
        m = re.search(r'step (\d+)/(\d+) \| (?:main|train) ([0-9.]+).*?val ([0-9.]+)', line)
        if m:
            pts[int(m.group(1))] = float(m.group(4))
        f = re.search(r'FINAL (\S+) \| val ([0-9.]+)', line)
        if f:
            fin = float(f.group(2))
    return pts, fin


arms = {}
for p in sorted(glob.glob(os.path.join(BASE, 'runs_w2', 'w2_*.out'))):
    name = os.path.basename(p)[:-4]
    pts, fin = parse(p)
    if pts:
        arms[name] = (pts, fin)

gpt_pts, _ = parse(os.path.join(BASE, 'runs_depth', 'gpt2_30m.out'))

print('GPT-2 (matched 30M schedule) steps:', sorted(gpt_pts)[:3], '...', sorted(gpt_pts)[-2:])
steps = sorted({s for pts, _ in arms.values() for s in pts})
print()
hdr = 'step   GPT-2  ' + '  '.join('%-14s' % a.replace('w2_', '') for a in arms)
print(hdr)
for s in steps:
    g = gpt_pts.get(s)
    row = '%5d  %7s  ' % (s, ('%.4f' % g) if g is not None else '   -  ')
    for a in arms:
        v = arms[a][0].get(s)
        if v is None:
            row += '%-14s  ' % '-'
        else:
            d = '' if g is None else '%+.3f' % (v - g)
            row += '%-7.4f %-6s  ' % (v, d)
    print(row)
print()
print('FINAL values:')
for a in arms:
    print('  %-16s %s' % (a, ('%.4f' % arms[a][1]) if arms[a][1] is not None else 'running'))
